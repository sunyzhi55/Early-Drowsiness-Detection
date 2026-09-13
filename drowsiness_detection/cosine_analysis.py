"""Cosine similarity analysis for blink feature distributions.

Computes two types of cosine similarity between each individual's mean blink
feature vector and group-level feature vectors:

1. **Internal (within-group)**: person vs. group of the *same* status
   (e.g. alert person vs. group alert baseline, excluding self).
2. **Cross (between-group)**: person vs. group of the *opposite* status
   (e.g. alert person vs. group sleepy/fatigue baseline).

Both are computed separately for easy and hard difficulty levels.

Usage:
    python -m drowsiness_detection.cosine_analysis \
        --features artifacts/features.csv \
        --output artifacts/cosine_analysis.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .sequences import _events_to_blink_features
from .mmd_analysis import load_blink_features_for_video


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Parameters
    ----------
    a, b : 1-D arrays of the same length.

    Returns
    -------
    float in [-1, 1].  Returns 0.0 if either vector has zero norm.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def compute_cosine_analysis(
    features_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute internal and cross-group cosine similarity per subject.

    For each subject, in each condition (easy/hard × alert/sleepy):

    * **internal_sim**: cosine similarity between the person's mean blink
      feature vector and the *group mean* of the same status (excluding self).
    * **cross_sim**: cosine similarity between the person's mean blink feature
      vector and the *group mean* of the opposite status.

    The group mean is the average of per-subject mean vectors (each subject
    contributes equally regardless of how many blinks they have).

    Parameters
    ----------
    features_csv : path
        Path to features CSV with columns: subject_id, status, difficulty,
        label, fps, blink_events_path
    output_csv : path, optional
        If provided, saves results to this CSV path.

    Returns
    -------
    results : pd.DataFrame
    """
    features_csv = Path(features_csv)
    frame = pd.read_csv(features_csv, dtype={"subject_id": str})

    required = {"subject_id", "status", "difficulty", "blink_events_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Features CSV missing required columns: {sorted(missing)}")

    # ---- Load blink features per video ----
    video_features: dict[tuple[str, str, str], np.ndarray] = {}
    for _, row in frame.iterrows():
        key = (str(row["subject_id"]), str(row["status"]).lower(), str(row["difficulty"]).lower())
        feats = load_blink_features_for_video(row)
        if len(feats) > 0:
            video_features[key] = feats

    subjects = sorted({k[0] for k in video_features.keys()})
    difficulties = ["easy", "hard"]
    statuses = ["alert", "sleepy"]

    # ---- Build per-subject mean feature vectors ----
    # person_mean[subject, status, difficulty] -> 1-D array of shape (4,)
    person_means: dict[tuple[str, str, str], np.ndarray] = {}
    for key, feats in video_features.items():
        person_means[key] = feats.mean(axis=0)

    # ---- Build group mean vectors per (status, difficulty) ----
    # Group mean = average of per-subject means (equal weight)
    group_means: dict[tuple[str, str], np.ndarray] = {}
    for status in statuses:
        for diff in difficulties:
            means_for_group = []
            for subj in subjects:
                key = (subj, status, diff)
                if key in person_means:
                    means_for_group.append(person_means[key])
            if means_for_group:
                group_means[(status, diff)] = np.mean(means_for_group, axis=0)

    # ---- Compute cosine similarities ----
    # Output columns per difficulty:
    #   {diff}_alert_internal_sim,  {diff}_alert_cross_sim
    #   {diff}_sleepy_internal_sim, {diff}_sleepy_cross_sim
    col_names = []
    for diff in difficulties:
        for status in statuses:
            col_names.append(f"{diff}_{status}_internal_sim")
            col_names.append(f"{diff}_{status}_cross_sim")

    results: list[dict[str, object]] = []
    for subj in subjects:
        row_dict: dict[str, object] = {"subject_id": subj}

        for diff in difficulties:
            for status in statuses:
                internal_col = f"{diff}_{status}_internal_sim"
                cross_col = f"{diff}_{status}_cross_sim"
                key = (subj, status, diff)

                if key not in person_means:
                    row_dict[internal_col] = np.nan
                    row_dict[cross_col] = np.nan
                    continue

                p_mean = person_means[key]

                # -- Internal: person vs group SAME status (exclude self) --
                same_status_means = []
                for s in subjects:
                    if s == subj:
                        continue
                    k = (s, status, diff)
                    if k in person_means:
                        same_status_means.append(person_means[k])

                if same_status_means:
                    group_same_mean = np.mean(same_status_means, axis=0)
                    row_dict[internal_col] = cosine_similarity(p_mean, group_same_mean)
                else:
                    row_dict[internal_col] = np.nan

                # -- Cross: person vs group OPPOSITE status --
                opposite_status = "sleepy" if status == "alert" else "alert"
                group_opp = group_means.get((opposite_status, diff))
                if group_opp is not None:
                    row_dict[cross_col] = cosine_similarity(p_mean, group_opp)
                else:
                    row_dict[cross_col] = np.nan

        results.append(row_dict)

    # ---- Mean and std summary rows ----
    if results:
        avg_row: dict[str, object] = {"subject_id": "mean"}
        std_row: dict[str, object] = {"subject_id": "std"}
        for col in col_names:
            vals = [r[col] for r in results if not np.isnan(r.get(col, np.nan))]
            if vals:
                avg_row[col] = float(np.mean(vals))
                std_row[col] = float(np.std(vals))
            else:
                avg_row[col] = np.nan
                std_row[col] = np.nan
        results.append(avg_row)
        results.append(std_row)

    result_df = pd.DataFrame(results)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(output_path, index=False)
        print(f"Saved cosine similarity analysis to {output_path}")

    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute cosine similarity between individual and group blink features"
    )
    parser.add_argument(
        "--features",
        default="artifacts/features.csv",
        help="Path to features CSV (default: artifacts/features.csv)",
    )
    parser.add_argument(
        "--output",
        default="artifacts/cosine_analysis.csv",
        help="Output CSV path (default: artifacts/cosine_analysis.csv)",
    )
    args = parser.parse_args()

    result = compute_cosine_analysis(args.features, args.output)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
