from __future__ import annotations

from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Discretization constants
# ---------------------------------------------------------------------------

SCORE_THRESHOLD = 5.0
"""Scores >= threshold are classified as sleepy (1), otherwise alert (0)."""


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def scores_to_binary(scores: np.ndarray) -> np.ndarray:
    """Discretise ``[0, 10]`` regression scores into binary labels.

    * 0 → Alert   (``score < SCORE_THRESHOLD``)
    * 1 → Sleepy  (``score >= SCORE_THRESHOLD``)
    """
    flat = scores.reshape(-1)
    return (flat >= SCORE_THRESHOLD).astype(np.int64)


def scores_to_probability(scores: np.ndarray) -> np.ndarray:
    """Map ``[0, 10]`` regression scores to a probability in ``[0, 1]``.

    Simply ``clip(score / 10, 0, 1)``.
    """
    flat = np.clip(scores.reshape(-1), 0.0, 10.0)
    return (flat / 10.0).astype(np.float64)


# ---------------------------------------------------------------------------
# Sequence-level metrics
# ---------------------------------------------------------------------------

def compute_sequence_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, object]:
    """Compute binary classification metrics at the **sequence** (per-window) level.

    Parameters
    ----------
    labels:
        Ground-truth regression scores, shape ``[N]`` or ``[N, 1]``.
    scores:
        Model-predicted regression scores, same shape as *labels*.

    Returns
    -------
    dict
        ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``auroc``, ``confusion_matrix`` (``[[TN, FP], [FN, TP]]``), ``support``.
    """
    import torch
    from torchmetrics.functional.classification import (
        binary_accuracy,
        binary_auroc,
        binary_confusion_matrix,
        binary_f1_score,
        binary_precision,
        binary_recall,
    )

    y_true = torch.from_numpy(scores_to_binary(labels))
    y_pred = torch.from_numpy(scores_to_binary(scores))
    y_prob = torch.from_numpy(scores_to_probability(scores))
    n = y_true.numel()

    acc = float(binary_accuracy(y_pred, y_true, threshold=0.5))
    prec = float(binary_precision(y_pred, y_true, threshold=0.5))
    rec = float(binary_recall(y_pred, y_true, threshold=0.5))
    f1 = float(binary_f1_score(y_pred, y_true, threshold=0.5))

    try:
        auroc = float(binary_auroc(y_prob, y_true))
    except (ValueError, RuntimeError):
        auroc = 0.0

    cm = binary_confusion_matrix(y_pred, y_true, threshold=0.5).tolist()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auroc": auroc,
        "confusion_matrix": cm,
        "support": int(n),
    }


# ---------------------------------------------------------------------------
# Video-level metrics  (majority voting — paper Sec. 4.2)
# ---------------------------------------------------------------------------

def compute_video_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    video_ids: Sequence[str],
) -> dict[str, object]:
    """Compute binary classification metrics at the **video** level.

    Each sliding-window score is first discretised into alert/sleepy.  The
    final video prediction is the **most frequent class** across all windows
    (majority voting, as described in the paper).

    Returns an empty dict when *video_ids* is empty.
    """
    if not video_ids:
        return {}

    video_pred_classes, video_true_classes = _majority_vote(labels, scores, video_ids)

    import torch
    from torchmetrics.functional.classification import (
        binary_accuracy,
        binary_auroc,
        binary_confusion_matrix,
        binary_f1_score,
        binary_precision,
        binary_recall,
    )

    y_true = torch.from_numpy(video_true_classes)
    y_pred = torch.from_numpy(video_pred_classes)
    n = y_true.numel()

    # Build per-video probability tensors for AUROC
    y_prob = _video_vote_probs(labels, scores, video_ids)
    y_prob_t = torch.from_numpy(y_prob)

    acc = float(binary_accuracy(y_pred, y_true, threshold=0.5))
    prec = float(binary_precision(y_pred, y_true, threshold=0.5))
    rec = float(binary_recall(y_pred, y_true, threshold=0.5))
    f1 = float(binary_f1_score(y_pred, y_true, threshold=0.5))

    try:
        auroc = float(binary_auroc(y_prob_t, y_true))
    except (ValueError, RuntimeError):
        auroc = 0.0

    cm = binary_confusion_matrix(y_pred, y_true, threshold=0.5).tolist()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auroc": auroc,
        "confusion_matrix": cm,
        "support": int(n),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _majority_vote(
    labels: np.ndarray,
    scores: np.ndarray,
    video_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-video majority vote: discretise each window, take the mode.

    Returns ``(video_pred_classes, video_true_classes)`` as int64 arrays
    with values in {0, 1}.
    """
    window_classes = scores_to_binary(scores)
    true_classes = scores_to_binary(labels)

    unique_ids = sorted(set(video_ids))
    pred = np.empty(len(unique_ids), dtype=np.int64)
    truth = np.empty(len(unique_ids), dtype=np.int64)

    for idx, vid in enumerate(unique_ids):
        mask = np.array([v == vid for v in video_ids])
        vc = window_classes[mask]
        counts = np.bincount(vc, minlength=2)
        pred[idx] = int(np.argmax(counts))
        truth[idx] = true_classes[mask][0]

    return pred, truth


def _video_vote_probs(
    labels: np.ndarray,
    scores: np.ndarray,
    video_ids: Sequence[str],
) -> np.ndarray:
    """Average per-window probabilities per video for AUROC.

    Returns shape ``[V, 2]`` where column 1 is the sleepy probability.
    """
    p = scores_to_probability(scores)  # [N]

    unique_ids = sorted(set(video_ids))
    out = np.empty((len(unique_ids), 2), dtype=np.float64)
    for idx, vid in enumerate(unique_ids):
        mask = np.array([v == vid for v in video_ids])
        mean_p = p[mask].mean()
        out[idx, 0] = 1.0 - mean_p
        out[idx, 1] = mean_p
    return out
