from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from .metrics import (
    SCORE_THRESHOLD,
    compute_sequence_metrics,
    compute_video_metrics,
    scores_to_binary,
    scores_to_probability,
)
from .sequences import SequenceDataset, load_sequence_dataset


def train_classifier(
    features_csv: str | Path,
    model_out: str | Path,
    metrics_out: str | Path | None = None,
    *,
    window_size: int = 30,
    stride: int = 2,
    batch_size: int = 64,
    num_epochs: int = 80,
    learning_rate: float = 0.000053,
    loss_threshold: float = 1.253,
    dropout_p: float = 0.0,
    device: str | None = None,
    cv_splits: int = 5,
    validation_strategy: str = "group-k-fold",
    normalize: bool = True,
    difficulty: str = "all",
) -> dict[str, object]:
    return train_hmslstm_classifier(
        features_csv=features_csv,
        model_out=model_out,
        metrics_out=metrics_out,
        window_size=window_size,
        stride=stride,
        batch_size=batch_size,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        loss_threshold=loss_threshold,
        dropout_p=dropout_p,
        device=device,
        cv_splits=cv_splits,
        validation_strategy=validation_strategy,
        normalize=normalize,
        difficulty=difficulty,
    )


def train_hmslstm_classifier(
    features_csv: str | Path,
    model_out: str | Path,
    metrics_out: str | Path | None = None,
    *,
    window_size: int = 30,
    stride: int = 2,
    batch_size: int = 64,
    num_epochs: int = 80,
    learning_rate: float = 0.000053,
    loss_threshold: float = 1.253,
    dropout_p: float = 0.0,
    device: str | None = None,
    cv_splits: int = 5,
    validation_strategy: str = "group-k-fold",
    normalize: bool = True,
    difficulty: str = "all",
) -> dict[str, object]:
    torch, DataLoader, TensorDataset, HMSLSTMRegressor = _load_torch_training_objects()
    dataset = load_sequence_dataset(
        features_csv,
        window_size=window_size,
        stride=stride,
        normalize=normalize,
        difficulty=difficulty,
    )
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    folds = make_group_folds(dataset.video_ids, n_splits=cv_splits) if validation_strategy == "group-k-fold" else []
    fold_metrics: list[dict[str, object]] = []
    best_fold_model_state: dict | None = None
    best_fold_f1 = -1.0

    for fold_index, (train_indices, test_indices) in enumerate(folds, start=1):
        test_video_ids = [dataset.video_ids[i] for i in test_indices]
        print(f"\n{'='*60}")
        print(f"Fold {fold_index}/{len(folds)}: {len(train_indices)} train, {len(test_indices)} test sequences")
        print(f"Test subjects: {sorted({dataset.video_ids[i] for i in test_indices})}")
        print(f"{'='*60}")

        fold_model, fold_history, best_epoch = fit_hmslstm_model(
            torch=torch,
            DataLoader=DataLoader,
            TensorDataset=TensorDataset,
            HMSLSTMRegressor=HMSLSTMRegressor,
            sequences=dataset.sequences[train_indices],
            labels=dataset.labels[train_indices],
            window_size=window_size,
            batch_size=batch_size,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            loss_threshold=loss_threshold,
            dropout_p=dropout_p,
            device=selected_device,
            test_sequences=dataset.sequences[test_indices],
            test_labels=dataset.labels[test_indices],
            test_video_ids=test_video_ids,
        )

        fold_record: dict[str, object] = {
            "fold": fold_index,
            "train_sequences": int(len(train_indices)),
            "test_sequences": int(len(test_indices)),
            "test_subjects": sorted({dataset.video_ids[i] for i in test_indices}),
            "history": fold_history,
        }
        if best_epoch is not None:
            fold_record["best_epoch"] = best_epoch.get("epoch")
            fold_record["best_train_loss"] = best_epoch.get("train_loss")
            fold_record["best_train_accuracy"] = best_epoch.get("train_accuracy")
            fold_record["sequence_level"] = best_epoch["sequence_level"]
            if "video_level" in best_epoch:
                fold_record["video_level"] = best_epoch["video_level"]
            seq_f1 = best_epoch["sequence_level"]["f1"]
            print(f"\nFold {fold_index} best epoch {best_epoch['epoch']}: "
                  f"seq_f1={seq_f1:.4f} seq_acc={best_epoch['sequence_level']['accuracy']:.4f}")
            if seq_f1 > best_fold_f1:
                best_fold_f1 = seq_f1
                best_fold_model_state = {k: v.cpu().clone() for k, v in fold_model.state_dict().items()}
        else:
            # No test data was provided, do a final evaluation
            fold_eval = evaluate_hmslstm_model(
                torch=torch,
                model=fold_model,
                sequences=dataset.sequences[test_indices],
                labels=dataset.labels[test_indices],
                video_ids=test_video_ids,
                device=selected_device,
            )
            fold_record["sequence_level"] = fold_eval["sequence_level"]
            if "video_level" in fold_eval:
                fold_record["video_level"] = fold_eval["video_level"]
            fold_record["last_epoch_loss"] = fold_history[-1]["loss"] if fold_history else None
            # Track best model by last epoch
            if best_fold_model_state is None:
                best_fold_model_state = {k: v.cpu().clone() for k, v in fold_model.state_dict().items()}

        fold_metrics.append(fold_record)

    # ---- Aggregate metrics across folds ----
    metrics: dict[str, object] = {
        "model": "HMSLSTMRegressor",
        "validation_strategy": validation_strategy,
        "difficulty": difficulty,
        "cv_splits_requested": int(cv_splits),
        "cv_splits_used": int(len(fold_metrics)),
        "num_sequences": int(dataset.sequences.shape[0]),
        "num_videos": int(len(set(dataset.video_ids))),
        "window_size": int(window_size),
        "stride": int(stride),
        "num_epochs": int(num_epochs),
        "normalized": bool(dataset.normalized),
        "fold_metrics": fold_metrics,
    }

    if fold_metrics:
        metric_keys = ["accuracy", "precision", "recall", "f1", "auroc"]
        cv_seq: dict[str, object] = {}
        for k in metric_keys:
            vals = [fm["sequence_level"][k] for fm in fold_metrics if "sequence_level" in fm]
            if vals:
                cv_seq[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        has_video = any("video_level" in fm for fm in fold_metrics)
        cv_vid: dict[str, object] = {}
        if has_video:
            for k in metric_keys:
                vals = [fm["video_level"][k] for fm in fold_metrics if "video_level" in fm]
                if vals:
                    cv_vid[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        metrics["cv_sequence_metrics"] = cv_seq
        if cv_vid:
            metrics["cv_video_metrics"] = cv_vid

        # Print summary
        print(f"\n{'='*60}")
        print("Cross-Validation Summary (sequence level)")
        print(f"{'='*60}")
        for k in metric_keys:
            if k in cv_seq:
                print(f"  {k:>10s}: {cv_seq[k]['mean']:.4f} +/- {cv_seq[k]['std']:.4f}")
    else:
        metrics["validation_note"] = "cross-validation skipped: fewer than two groups or disabled"

    # ---- Save best fold model ----
    output = Path(model_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_state = best_fold_model_state if best_fold_model_state is not None else {}
    torch.save(
        {
            "state_dict": save_state,
            "config": {"step_size": window_size, "dropout_p": dropout_p},
            "metrics": metrics,
        },
        output,
    )

    # ---- Save fold metrics CSV ----
    _save_fold_metrics_csv(fold_metrics, output.parent / "fold_metrics.csv")

    if metrics_out is not None:
        metrics_path = Path(metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def fit_hmslstm_model(
    *,
    torch,
    DataLoader,
    TensorDataset,
    HMSLSTMRegressor,
    sequences: np.ndarray,
    labels: np.ndarray,
    window_size: int,
    batch_size: int,
    num_epochs: int,
    learning_rate: float,
    loss_threshold: float,
    dropout_p: float,
    device,
    test_sequences: np.ndarray | None = None,
    test_labels: np.ndarray | None = None,
    test_video_ids: list[str] | None = None,
):
    x = torch.from_numpy(sequences).float()
    y = torch.from_numpy(labels).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, drop_last=True)
    model = HMSLSTMRegressor(step_size=window_size, dropout_p=dropout_p).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []

    best_f1 = -1.0
    best_state: dict | None = None
    best_epoch_metrics: dict[str, object] | None = None
    has_test = test_sequences is not None and test_labels is not None

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        batches = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_x, batch_y in pbar:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions, _ = model(batch_x)
            loss = hmslstm_regression_loss(predictions, batch_y, threshold=loss_threshold, model=model)
            loss_val = float(loss.detach().cpu())
            acc_val = sequence_accuracy(batch_y.detach().cpu().numpy(), predictions.detach().cpu().numpy())
            loss.backward()
            optimizer.step()
            total_loss += loss_val
            total_accuracy += acc_val
            batches += 1
            pbar.set_postfix({"loss": f"{loss_val:.4f}", "acc": f"{acc_val:.4f}"})
        avg_loss = total_loss / max(batches, 1)
        avg_acc = total_accuracy / max(batches, 1)
        history.append({"epoch": float(epoch + 1), "loss": avg_loss, "sequence_accuracy": avg_acc})

        # ---- Evaluate on test set and track best epoch ----
        if has_test:
            epoch_eval = evaluate_hmslstm_model(
                torch=torch,
                model=model,
                sequences=test_sequences,
                labels=test_labels,
                video_ids=test_video_ids or [],
                device=device,
            )
            seq_f1 = epoch_eval["sequence_level"]["f1"]
            if seq_f1 > best_f1:
                best_f1 = seq_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch_metrics = {
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "train_accuracy": avg_acc,
                    **epoch_eval,
                }

    # Restore the best checkpoint if we tracked one
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_epoch_metrics


def evaluate_hmslstm_model(*, torch, model, sequences: np.ndarray, labels: np.ndarray, video_ids: list[str], device) -> dict[str, object]:
    """Run inference and compute comprehensive binary classification metrics.

    Returns a dict with ``sequence_level`` and ``video_level`` sub-dicts,
    each containing accuracy, precision, recall, F1, AUROC, and a confusion
    matrix.
    """
    model.eval()
    with torch.no_grad():
        predictions, _ = model(torch.from_numpy(sequences).float().to(device))
    scores = predictions.detach().cpu().numpy()

    seq_metrics = compute_sequence_metrics(labels, scores)
    vid_metrics = compute_video_metrics(labels, scores, video_ids)

    result: dict[str, object] = {"sequence_level": seq_metrics}
    if vid_metrics:
        result["video_level"] = vid_metrics
    return result


def make_group_folds(video_ids: list[str], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(video_ids, dtype=str)
    unique_groups = sorted(set(groups.tolist()))
    split_count = min(max(int(n_splits), 1), len(unique_groups))
    if split_count < 2:
        return []
    group_buckets = [unique_groups[index::split_count] for index in range(split_count)]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_indices = np.arange(len(groups))
    for bucket in group_buckets:
        test_mask = np.isin(groups, bucket)
        test_indices = all_indices[test_mask]
        train_indices = all_indices[~test_mask]
        if len(test_indices) and len(train_indices):
            folds.append((train_indices, test_indices))
    return folds


def predict_from_events(
    events_csv: str | Path,
    model_path: str | Path,
    *,
    fps: float = 30.0,
    window_size: int | None = None,
    stride: int = 2,
    device: str | None = None,
) -> dict[str, object]:
    """Run inference on a single video's blink-event CSV.

    Note: per-individual normalisation is **not** applied here because a
    calibration (alert baseline) video is unavailable at prediction time.
    """
    torch, _, _, HMSLSTMRegressor = _load_torch_training_objects()
    from .sequences import build_sequences_from_events

    checkpoint = torch.load(model_path, map_location="cpu")
    config = checkpoint.get("config", {})
    step_size = int(window_size or config.get("step_size", 30))
    events = pd.read_csv(events_csv)
    sequences = build_sequences_from_events(events, fps=fps, window_size=step_size, stride=stride)
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = HMSLSTMRegressor(step_size=step_size, dropout_p=float(config.get("dropout_p", 0.0))).to(selected_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        predictions, _ = model(torch.from_numpy(sequences).float().to(selected_device))
    scores = predictions.detach().cpu().numpy().reshape(-1)

    # Binary majority vote
    window_classes = scores_to_binary(scores)
    counts = np.bincount(window_classes, minlength=2)
    predicted_class = int(np.argmax(counts))
    mean_prob = float(scores_to_probability(scores).mean())

    label_names = {0: "alert", 1: "sleepy"}
    return {
        "prediction": label_names[predicted_class],
        "score": float(np.mean(scores)),
        "probabilities": {
            "alert": float(1.0 - mean_prob),
            "sleepy": float(mean_prob),
        },
        "sequence_scores": [float(v) for v in scores],
    }


def hmslstm_regression_loss(predictions, labels, threshold: float, model) -> object:
    import torch

    error = torch.abs(predictions - labels)
    loss = torch.clamp(torch.square(error) - threshold, min=0.0).mean()
    l2_loss = torch.tensor(0.0, device=predictions.device)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and "weight" in name:
            l2_loss = l2_loss + torch.sum(parameter * parameter) / 2.0
    return loss + 0.1 * l2_loss


def sequence_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Quick binary accuracy helper used inside the training loop."""
    true_classes = scores_to_binary(labels)
    pred_classes = scores_to_binary(predictions)
    return float(np.mean(true_classes == pred_classes)) if true_classes.size else 0.0


def _save_fold_metrics_csv(fold_metrics: list[dict[str, object]], csv_path: Path) -> None:
    """Save per-fold best-epoch metrics to a CSV with mean and std summary rows."""
    if not fold_metrics:
        return

    metric_keys = ["accuracy", "precision", "recall", "f1", "auroc"]
    rows: list[dict[str, object]] = []

    for fm in fold_metrics:
        row: dict[str, object] = {
            "fold": fm.get("fold"),
            "best_epoch": fm.get("best_epoch"),
            "test_subjects": ", ".join(fm.get("test_subjects", [])),
        }
        seq = fm.get("sequence_level", {})
        for k in metric_keys:
            row[f"seq_{k}"] = seq.get(k)
        vid = fm.get("video_level", {})
        for k in metric_keys:
            row[f"vid_{k}"] = vid.get(k)
        rows.append(row)

    frame = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute mean and std for numeric sequence-level columns
    seq_cols = [f"seq_{k}" for k in metric_keys]
    vid_cols = [f"vid_{k}" for k in metric_keys]
    all_metric_cols = [c for c in seq_cols + vid_cols if c in frame.columns]

    mean_row = {"fold": "mean", "best_epoch": "", "test_subjects": ""}
    std_row = {"fold": "std", "best_epoch": "", "test_subjects": ""}
    for col in all_metric_cols:
        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
        if len(vals):
            mean_row[col] = float(vals.mean())
            std_row[col] = float(vals.std())
        else:
            mean_row[col] = None
            std_row[col] = None

    summary = pd.DataFrame([mean_row, std_row])
    result = pd.concat([frame, summary], ignore_index=True)
    result.to_csv(csv_path, index=False)
    print(f"Saved fold metrics to {csv_path}")


def _load_torch_training_objects():
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        from .hmslstm_torch import HMSLSTMRegressor
    except ImportError as exc:
        raise RuntimeError("HMSLSTM training requires PyTorch. Install torch from requirements.txt first.") from exc
    return torch, DataLoader, TensorDataset, HMSLSTMRegressor
