"""Maximum Mean Discrepancy (MMD) analysis for blink feature distributions.

Computes MMD between each individual's blink features (per condition) and
the group alert baseline for the matching difficulty level.

Usage:
    python -m drowsiness_detection.mmd_analysis \
        --features artifacts/features.csv \
        --output artifacts/mmd_analysis.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .sequences import _events_to_blink_features


def rbf_kernel(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    """Compute RBF (Gaussian) kernel matrix between X and Y.

    Parameters
    ----------
    X : array of shape (n, d)
    Y : array of shape (m, d)
    sigma : bandwidth parameter

    Returns
    -------
    K : array of shape (n, m)
    """
    dists = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-dists / (2 * sigma ** 2))


def compute_mmd(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: float | None = None,
) -> float:
    """Compute unbiased MMD^2 between samples X and Y using RBF kernel.

    Uses median heuristic for bandwidth selection if sigma is not provided.

    Parameters
    ----------
    X : array of shape (n, d)
        Samples from distribution P
    Y : array of shape (m, d)
        Samples from distribution Q
    sigma : float, optional
        RBF bandwidth. If None, uses median of pairwise distances.

    Returns
    -------
    mmd_squared : float
        Unbiased estimate of MMD^2(P, Q)
    """
    if len(X) < 2 or len(Y) < 2:
        return 0.0

    # Median heuristic for bandwidth
    if sigma is None:
        combined = np.vstack([X, Y])
        pairwise_dists = cdist(combined, combined, metric="sqeuclidean")
        median_dist = np.median(pairwise_dists[pairwise_dists > 0])
        sigma = np.sqrt(median_dist / 2)
        if sigma < 1e-8:
            sigma = 1.0

    # Compute kernel matrices
    K_XX = rbf_kernel(X, X, sigma)
    K_YY = rbf_kernel(Y, Y, sigma)
    K_XY = rbf_kernel(X, Y, sigma)

    n, m = len(X), len(Y)

    # Unbiased estimator: exclude diagonal for XX and YY
    # MMD^2 = E[k(x,x')] + E[k(y,y')] - 2*E[k(x,y)]
    mmd_sq = (
        K_XX.sum() / (n * (n - 1))
        + K_YY.sum() / (m * (m - 1))
        - 2 * K_XY.mean()
    )

    return float(mmd_sq)


def load_blink_features_for_video(
    features_row: pd.Series,
) -> np.ndarray:
    """Load and compute 4D blink features for a single video.

    Parameters
    ----------
    features_row : pd.Series
        Row from features CSV with 'blink_events_path' and optionally 'fps'

    Returns
    -------
    features : array of shape (n_blinks, 4)
        Blink features: [frequency, amplitude, duration, velocity]
    """
    events_path = Path(str(features_row["blink_events_path"]))
    if not events_path.is_file():
        return np.zeros((0, 4), dtype=np.float32)

    events = pd.read_csv(events_path)
    fps = float(features_row["fps"]) if "fps" in features_row and not pd.isna(features_row.get("fps")) else 30.0

    return _events_to_blink_features(events, fps=fps)


def compute_mmd_analysis(
    features_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute MMD between each person's blink features and group alert baseline.

    For each subject and each condition (easy/hard × alert/sleepy), computes
    MMD between that person's blink features and the pooled group alert baseline
    for the matching difficulty.

    The group baseline excludes the current subject to avoid trivial self-comparison.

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
        DataFrame with columns: subject_id, easy_alert_mmd, easy_sleepy_mmd,
        hard_alert_mmd, hard_sleepy_mmd
    """
    features_csv = Path(features_csv)
    frame = pd.read_csv(features_csv, dtype={"subject_id": str})

    required = {"subject_id", "status", "difficulty", "blink_events_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Features CSV missing required columns: {sorted(missing)}")

    # Load blink features for each video
    video_features: dict[tuple[str, str, str], np.ndarray] = {}
    for _, row in frame.iterrows():
        key = (str(row["subject_id"]), str(row["status"]).lower(), str(row["difficulty"]).lower())
        feats = load_blink_features_for_video(row)
        if len(feats) > 0:
            video_features[key] = feats

    subjects = sorted({k[0] for k in video_features.keys()})
    difficulties = ["easy", "hard"]
    statuses = ["alert", "sleepy"]

    # Build group alert baselines per difficulty (pooled across all subjects)
    group_baselines: dict[str, np.ndarray] = {}
    for diff in difficulties:
        baseline_feats = []
        for subj, status, d in video_features.keys():
            if d == diff and status == "alert":
                baseline_feats.append(video_features[(subj, status, d)])
        if baseline_feats:
            group_baselines[diff] = np.vstack(baseline_feats)
        else:
            group_baselines[diff] = np.zeros((0, 4), dtype=np.float32)

    # Compute MMD for each subject × condition
    results: list[dict[str, object]] = []
    for subj in subjects:
        row_dict: dict[str, object] = {"subject_id": subj}

        for diff in difficulties:
            baseline = group_baselines[diff]

            # Build baseline excluding current subject
            baseline_exclude = []
            for s, status, d in video_features.keys():
                if d == diff and status == "alert" and s != subj:
                    baseline_exclude.append(video_features[(s, status, d)])

            if baseline_exclude:
                baseline_no_self = np.vstack(baseline_exclude)
            else:
                baseline_no_self = baseline  # fallback if only one subject

            for status in statuses:
                col_name = f"{diff}_{status}_mmd"
                key = (subj, status, diff)

                if key not in video_features:
                    row_dict[col_name] = np.nan
                    continue

                person_feats = video_features[key]

                if len(person_feats) < 2 or len(baseline_no_self) < 2:
                    row_dict[col_name] = np.nan
                else:
                    mmd_val = compute_mmd(person_feats, baseline_no_self)
                    row_dict[col_name] = mmd_val

        results.append(row_dict)

    # Compute per-condition average (last row)
    if results:
        avg_row: dict[str, object] = {"subject_id": "mean"}
        for diff in difficulties:
            for status in statuses:
                col_name = f"{diff}_{status}_mmd"
                vals = [r[col_name] for r in results if not np.isnan(r.get(col_name, np.nan))]
                avg_row[col_name] = float(np.mean(vals)) if vals else np.nan
        results.append(avg_row)

        std_row: dict[str, object] = {"subject_id": "std"}
        for diff in difficulties:
            for status in statuses:
                col_name = f"{diff}_{status}_mmd"
                vals = [r[col_name] for r in results[:-1] if not np.isnan(r.get(col_name, np.nan))]
                std_row[col_name] = float(np.std(vals)) if vals else np.nan
        results.append(std_row)

    result_df = pd.DataFrame(results)

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(output_path, index=False)
        print(f"Saved MMD analysis to {output_path}")

    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute MMD between individual blink features and group alert baseline"
    )
    parser.add_argument(
        "--features",
        default="artifacts/features.csv",
        help="Path to features CSV (default: artifacts/features.csv)",
    )
    parser.add_argument(
        "--output",
        default="artifacts/mmd_analysis.csv",
        help="Output CSV path (default: artifacts/mmd_analysis.csv)",
    )
    args = parser.parse_args()

    result = compute_mmd_analysis(args.features, args.output)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
