from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .dataset import discover_training_videos, write_manifest
from .features import extract_video_features, write_blink_events
from .model import predict_from_events, train_classifier


def build_manifest(args: argparse.Namespace) -> None:
    records = discover_training_videos(args.data_root)
    frame = write_manifest(records, args.output)
    print(f"Wrote {len(frame)} videos to {args.output}")


def extract_features(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    rows: list[dict[str, object]] = []
    events_dir = Path(args.events_dir) if args.events_dir else None
    if events_dir:
        events_dir.mkdir(parents=True, exist_ok=True)

    for _, record in manifest.iterrows():
        summary, events = extract_video_features(
            record["video_path"],
            args.shape_predictor,
            closed_threshold=args.closed_threshold,
            resize_width=args.resize_width,
            max_frames=args.max_frames,
        )
        row = record.to_dict()
        row.update(summary)
        if events_dir:
            stem = f"{record['subject_id']}_{record['status']}_{record['difficulty']}_blink_events.csv"
            event_path = events_dir / stem
            write_blink_events(events, event_path)
            row["blink_events_path"] = str(event_path)
        rows.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} feature rows to {output}")


def train(args: argparse.Namespace) -> None:
    metrics = train_classifier(
        args.features,
        args.model_out,
        args.metrics_out,
        window_size=args.window_size,
        stride=args.stride,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        loss_threshold=args.loss_threshold,
        dropout_p=args.dropout_p,
        device=args.device,
        cv_splits=args.cv_splits,
        validation_strategy=args.validation_strategy,
        difficulty=args.difficulty,
    )
    print(json.dumps(metrics, indent=2))


def predict(args: argparse.Namespace) -> None:
    features, events = extract_video_features(
        args.video,
        args.shape_predictor,
        closed_threshold=args.closed_threshold,
        resize_width=args.resize_width,
        max_frames=args.max_frames,
    )
    events_path = Path(args.events_output) if args.events_output else Path("artifacts/predicted_events.csv")
    write_blink_events(events, events_path)
    result = predict_from_events(
        events_path,
        args.model,
        fps=float(features.get("fps", 30.0)),
        stride=args.stride,
        device=args.device,
    )
    result["feature_summary"] = features
    result["num_blinks"] = int(features["num_blinks"])
    result["perclos"] = float(features["perclos"])
    result["face_detection_rate"] = float(features["face_detection_rate"])

    output = Path(args.output) if args.output else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote prediction to {output}")
    else:
        print(json.dumps(result, indent=2))


def run_pipeline(args: argparse.Namespace) -> None:
    artifacts = Path(args.artifacts_dir)
    manifest = artifacts / "manifest.csv"
    features = artifacts / "features.csv"
    events = artifacts / "blink_events"
    model = artifacts / "models" / "hmslstm.pt"
    metrics = artifacts / "metrics.json"

    build_manifest(argparse.Namespace(data_root=args.data_root, output=manifest))
    extract_features(
        argparse.Namespace(
            manifest=manifest,
            shape_predictor=args.shape_predictor,
            output=features,
            events_dir=events,
            closed_threshold=args.closed_threshold,
            resize_width=args.resize_width,
            max_frames=args.max_frames,
        )
    )
    train(
        argparse.Namespace(
            features=features,
            model_out=model,
            metrics_out=metrics,
            window_size=args.window_size,
            stride=args.stride,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            loss_threshold=args.loss_threshold,
            dropout_p=args.dropout_p,
            device=args.device,
            cv_splits=args.cv_splits,
            validation_strategy=args.validation_strategy,
            difficulty=args.difficulty,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Early drowsiness detection pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("build-manifest", help="Scan Data_original for training videos")
    manifest.add_argument("--data-root", default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original")
    manifest.add_argument("--output", default="artifacts/manifest.csv")
    manifest.set_defaults(func=build_manifest)

    extract = subparsers.add_parser("extract-features", help="Extract blink-event features")
    extract.add_argument("--manifest", default="artifacts/manifest.csv")
    extract.add_argument("--shape-predictor", default="models/shape_predictor_68_face_landmarks.dat")
    extract.add_argument("--output", default="artifacts/features.csv")
    extract.add_argument("--events-dir", default="artifacts/blink_events")
    _add_feature_args(extract)
    extract.set_defaults(func=extract_features)

    train_parser = subparsers.add_parser("train", help="Train the PyTorch HMSLSTM regressor")
    _add_training_args(train_parser)
    train_parser.add_argument("--features", default="artifacts/features.csv")
    train_parser.add_argument("--model-out", default="artifacts/models/hmslstm.pt")
    train_parser.add_argument("--metrics-out", default="artifacts/metrics.json")
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict", help="Predict alert/sleepy for one video")
    predict_parser.add_argument("--video", required=True)
    predict_parser.add_argument("--model", default="artifacts/models/hmslstm.pt")
    predict_parser.add_argument("--shape-predictor", required=True)
    predict_parser.add_argument("--output", default="artifacts/predictions.csv")
    predict_parser.add_argument("--events-output", default="artifacts/predicted_events.csv")
    predict_parser.add_argument("--stride", type=int, default=2)
    predict_parser.add_argument("--device", default="cuda:1")
    _add_feature_args(predict_parser)
    predict_parser.set_defaults(func=predict)

    pipeline = subparsers.add_parser("run-pipeline", help="Build manifest, extract features, and train")
    pipeline.add_argument("--data-root", default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original")
    pipeline.add_argument("--shape-predictor", default="models/shape_predictor_68_face_landmarks.dat")
    pipeline.add_argument("--artifacts-dir", default="artifacts")
    _add_feature_args(pipeline)
    _add_training_args(pipeline)
    pipeline.set_defaults(func=run_pipeline)
    return parser


def _add_feature_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--closed-threshold", type=float, default=0.2)
    parser.add_argument("--resize-width", type=int, default=450)
    parser.add_argument("--max-frames", type=int)


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.000053)
    parser.add_argument("--loss-threshold", type=float, default=1.253)
    parser.add_argument("--dropout-p", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--cv-splits", type=int, default=20)
    parser.add_argument("--validation-strategy", choices=["group-k-fold", "none"], default="group-k-fold")
    parser.add_argument("--difficulty", choices=["easy", "hard", "all"], default="easy",
                        help="Filter videos by difficulty level (default: easy)")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
