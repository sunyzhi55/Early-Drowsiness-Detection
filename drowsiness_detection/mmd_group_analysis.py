"""Group-level MMD analysis with internal (within-group) and cross (between-group) comparisons.

For each subject in each condition (easy/hard × alert/sleepy), computes:

1. **Internal MMD**: MMD between the person's blink feature distribution and
   the group distribution of the *same* status (excluding self).
2. **Cross MMD**: MMD between the person's blink feature distribution and
   the group distribution of the *opposite* status.

This mirrors the structure of ``cosine_analysis`` but uses MMD as the
distributional distance metric instead of cosine similarity on mean vectors.

Usage:
    python -m drowsiness_detection.mmd_group_analysis \
        --features artifacts/features.csv \
        --output artifacts/mmd_group_analysis.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .mmd_analysis import compute_mmd, load_blink_features_for_video


def compute_mmd_group_analysis(
    features_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute internal and cross-group MMD per subject per condition.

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
        One row per subject plus mean/std summary rows.  Columns per
        difficulty (easy/hard) × status (alert/sleepy):
        ``{diff}_{status}_internal_mmd`` and ``{diff}_{status}_cross_mmd``.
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

    # ---- Build group distributions per (status, difficulty) ----
    # Each group is the pooled blink features across all subjects in that condition
    group_dists: dict[tuple[str, str], np.ndarray] = {}
    for status in statuses:
        for diff in difficulties:
            feats_list = []
            for subj in subjects:
                key = (subj, status, diff)
                if key in video_features:
                    feats_list.append(video_features[key])
            if feats_list:
                group_dists[(status, diff)] = np.vstack(feats_list)

    # ---- Compute MMD for each subject × condition ----
    col_names = []
    for diff in difficulties:
        for status in statuses:
            col_names.append(f"{diff}_{status}_internal_mmd")
            col_names.append(f"{diff}_{status}_cross_mmd")

    results: list[dict[str, object]] = []
    for subj in subjects:
        row_dict: dict[str, object] = {"subject_id": subj}

        for diff in difficulties:
            for status in statuses:
                internal_col = f"{diff}_{status}_internal_mmd"
                cross_col = f"{diff}_{status}_cross_mmd"
                key = (subj, status, diff)

                if key not in video_features:
                    row_dict[internal_col] = np.nan
                    row_dict[cross_col] = np.nan
                    continue

                person_feats = video_features[key]

                # -- Internal: person vs group SAME status (exclude self) --
                same_feats_exclude = []
                for s in subjects:
                    if s == subj:
                        continue
                    k = (s, status, diff)
                    if k in video_features:
                        same_feats_exclude.append(video_features[k])

                if same_feats_exclude:
                    group_same_no_self = np.vstack(same_feats_exclude)
                    row_dict[internal_col] = compute_mmd(person_feats, group_same_no_self)
                else:
                    row_dict[internal_col] = np.nan

                # -- Cross: person vs group OPPOSITE status --
                opposite_status = "sleepy" if status == "alert" else "alert"
                group_opp = group_dists.get((opposite_status, diff))
                if group_opp is not None:
                    row_dict[cross_col] = compute_mmd(person_feats, group_opp)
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
        print(f"Saved group MMD analysis to {output_path}")

    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute internal and cross-group MMD between individual and group blink distributions"
    )
    parser.add_argument(
        "--features",
        default="artifacts/features.csv",
        help="Path to features CSV (default: artifacts/features.csv)",
    )
    parser.add_argument(
        "--output",
        default="artifacts/mmd_group_analysis.csv",
        help="Output CSV path (default: artifacts/mmd_group_analysis.csv)",
    )
    args = parser.parse_args()

    result = compute_mmd_group_analysis(args.features, args.output)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
