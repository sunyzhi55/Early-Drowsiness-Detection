from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SequenceDataset:
    sequences: np.ndarray
    labels: np.ndarray
    video_ids: list[str]
    statuses: list[str]
    normalized: bool = False


def build_sequences_from_events(
    events: pd.DataFrame,
    fps: float,
    window_size: int = 30,
    stride: int = 2,
) -> np.ndarray:
    blink_features = _events_to_blink_features(events, fps=fps)
    if blink_features.shape[0] <= window_size:
        output = np.zeros((1, window_size, 4), dtype=np.float32)
        output[0, -blink_features.shape[0] :, :] = blink_features
        return output

    count = ((blink_features.shape[0] - window_size) // stride) + 1
    sequences = np.zeros((count, window_size, 4), dtype=np.float32)
    for index in range(count):
        start = index * stride
        sequences[index] = blink_features[start : start + window_size]
    return sequences


def load_sequence_dataset(
    features_csv: str | Path,
    window_size: int = 30,
    stride: int = 2,
    normalize: bool = False,
    difficulty: str = "all",
    label_scale: float = 10.0,
) -> SequenceDataset:
    """Load and prepare sequence dataset from features CSV.

    Parameters
    ----------
    features_csv : str | Path
        Path to the features CSV file.
    window_size : int
        Number of blinks per sequence window.
    stride : int
        Stride for sliding window.
    normalize : bool
        Whether to apply per-individual z-score normalization.
    difficulty : str
        Filter by difficulty level: "easy", "hard", or "all" (default).
    label_scale : float
        Multiplier for labels (CSV has 0/1, model expects 0/10).

    Returns
    -------
    SequenceDataset
        Dataset containing sequences, labels, and metadata.
    """
    frame = pd.read_csv(features_csv, dtype={"subject_id": str})
    required = {"label", "blink_events_path"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"features CSV missing required columns: {sorted(missing)}")

    # ---- Filter by difficulty if column exists ----
    if difficulty != "all" and "difficulty" in frame.columns:
        frame = frame[frame["difficulty"].str.lower() == difficulty.lower()].copy()
        if frame.empty:
            raise ValueError(f"No videos found for difficulty='{difficulty}'")

    # ---- Per-individual z-score normalisation (paper Eq. 6) ----
    if normalize and "subject_id" in frame.columns:
        frame = _apply_subject_normalization(frame)

    sequences: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    video_ids: list[str] = []
    statuses: list[str] = []

    for row_index, row in frame.iterrows():
        events_path = Path(str(row["blink_events_path"]))
        if not events_path.is_file():
            raise FileNotFoundError(f"Blink events file does not exist: {events_path}")
        events = pd.read_csv(events_path)
        fps = float(row["fps"]) if "fps" in frame.columns and not pd.isna(row.get("fps")) else 30.0
        video_sequences = build_sequences_from_events(events, fps=fps, window_size=window_size, stride=stride)
        # Labels: CSV has 0/1, scale to 0/10 for regression
        raw_label = float(row["label"]) * label_scale
        sequences.append(video_sequences)
        labels.append(np.full((video_sequences.shape[0], 1), raw_label, dtype=np.float32))
        video_id = str(row["subject_id"]) if "subject_id" in frame.columns else str(row_index)
        status = str(row["status"]) if "status" in frame.columns else str(row["label"])
        video_ids.extend([video_id] * video_sequences.shape[0])
        statuses.extend([status] * video_sequences.shape[0])

    if not sequences:
        raise ValueError("No sequences were built from the feature CSV")
    return SequenceDataset(
        sequences=np.concatenate(sequences, axis=0).astype(np.float32),
        labels=np.concatenate(labels, axis=0).astype(np.float32),
        video_ids=video_ids,
        statuses=statuses,
        normalized=normalize,
    )


# ---------------------------------------------------------------------------
# Per-individual normalisation  (paper Sec. 4.2, Eq. 6)
# ---------------------------------------------------------------------------

def _apply_subject_normalization(frame: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalise blink features using per-subject alert baselines.

    For every subject the **first third** of blinks in the alert video(s) is
    used to compute per-feature mean and standard deviation.  Those statistics
    are then applied to normalise *all* blink events of that subject.

    If a subject has no alert video the events are left unchanged.
    """
    frame = frame.copy()
    BLINK_COLS = ("amplitude", "duration_sec", "velocity")

    # Probe the first blink-events file to discover which feature columns exist
    sample_cols: list[str] = []
    for path_str in frame["blink_events_path"].dropna():
        probe = pd.read_csv(str(path_str), nrows=0)
        sample_cols = [c for c in BLINK_COLS if c in probe.columns]
        break
    if not sample_cols:
        return frame
    blink_cols = sample_cols

    for subject_id in frame["subject_id"].unique():
        mask = frame["subject_id"] == subject_id
        alert_mask = mask & (frame["label"] == 0)
        alert_rows = frame[alert_mask]
        if alert_rows.empty:
            continue

        # ---- Collect alert blink features and compute baseline stats ----
        all_features: list[np.ndarray] = []
        for _, row in alert_rows.iterrows():
            events = pd.read_csv(row["blink_events_path"])
            for col in blink_cols:
                if col in events.columns:
                    all_features.append(pd.to_numeric(events[col], errors="coerce").fillna(0.0).to_numpy())

        if not all_features:
            continue

        # Re-read each alert video individually to get per-video first-third
        means: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        for _, row in alert_rows.iterrows():
            events = pd.read_csv(row["blink_events_path"])
            n = len(events)
            if n == 0:
                continue
            bunch_size = max(n // 3, 1)
            baseline = events.iloc[:bunch_size]
            feats = np.column_stack(
                [pd.to_numeric(baseline[c], errors="coerce").fillna(0.0).to_numpy() for c in blink_cols]
            )
            mu = feats.mean(axis=0)
            sigma = feats.std(axis=0)
            # Fallback to full-video stats when baseline variance is zero
            if np.any(sigma < 1e-8):
                full = np.column_stack(
                    [pd.to_numeric(events[c], errors="coerce").fillna(0.0).to_numpy() for c in blink_cols]
                )
                sigma_fallback = full.std(axis=0)
                sigma = np.where(sigma < 1e-8, sigma_fallback, sigma)
            means.append(mu)
            stds.append(sigma)

        if not means:
            continue

        mean = np.mean(means, axis=0)
        std = np.mean(stds, axis=0)
        std = np.where(std < 1e-8, 1.0, std)

        # ---- Apply to every video of this subject ----
        for idx in frame[mask].index:
            events_path = frame.loc[idx, "blink_events_path"]
            events = pd.read_csv(events_path)
            for i, col in enumerate(blink_cols):
                if col in events.columns:
                    vals = pd.to_numeric(events[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    events[col] = (vals - mean[i]) / std[i]
            events.to_csv(events_path, index=False)

    return frame


# ---------------------------------------------------------------------------
# Blink-feature extraction helpers
# ---------------------------------------------------------------------------

def _events_to_blink_features(events: pd.DataFrame, fps: float) -> np.ndarray:
    if events.empty:
        return np.zeros((0, 4), dtype=np.float32)

    features = np.zeros((len(events), 4), dtype=np.float32)
    end_frames = _numeric_column(events, "end_frame", np.arange(len(events), dtype=float))
    duration = _numeric_column(events, "duration_sec", np.zeros(len(events), dtype=float))
    amplitude = _numeric_column(events, "amplitude", np.zeros(len(events), dtype=float))
    velocity = _numeric_column(events, "velocity", np.zeros(len(events), dtype=float))
    if "velocity" not in events.columns:
        mean_closed = _numeric_column(events, "mean_closed_ear", np.zeros(len(events), dtype=float))
        velocity = amplitude / np.maximum(duration, 1e-6)
        velocity = np.where(np.isfinite(velocity), velocity, mean_closed)

    elapsed_frames = np.maximum(end_frames, 1.0)
    blink_index = np.arange(1, len(events) + 1, dtype=float)
    features[:, 0] = (blink_index / elapsed_frames * max(float(fps), 1e-6) * 100.0).astype(np.float32)
    features[:, 1] = amplitude.astype(np.float32)
    features[:, 2] = duration.astype(np.float32)
    features[:, 3] = velocity.astype(np.float32)
    return features


def _numeric_column(events: pd.DataFrame, name: str, default: np.ndarray) -> np.ndarray:
    if name not in events.columns:
        return np.asarray(default, dtype=float)
    return pd.to_numeric(events[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
