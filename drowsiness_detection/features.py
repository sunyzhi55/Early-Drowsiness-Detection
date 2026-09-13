from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BlinkEvent:
    start_frame: int
    end_frame: int
    peak_frame: int
    duration_sec: float
    amplitude: float
    mean_closed_ear: float
    velocity: float = 0.0


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.dist((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))


def eye_aspect_ratio(eye: Sequence[Sequence[float]]) -> float:
    if len(eye) != 6:
        raise ValueError("eye_aspect_ratio expects exactly six eye landmarks")
    vertical_a = _euclidean(eye[1], eye[5])
    vertical_b = _euclidean(eye[2], eye[4])
    horizontal = _euclidean(eye[0], eye[3])
    if horizontal <= 1e-8:
        return float("nan")
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def detect_blink_events_from_ear(
    ear_values: Iterable[float],
    fps: float,
    closed_threshold: float = 0.2,
    min_closed_frames: int = 2,
) -> list[BlinkEvent]:
    values = np.asarray([value for value in ear_values if not math.isnan(float(value))], dtype=float)
    if values.size == 0:
        return []

    events: list[BlinkEvent] = []
    start: int | None = None
    for index, ear in enumerate(values):
        if ear < closed_threshold and start is None:
            start = index
        is_open = ear >= closed_threshold
        is_last = index == values.size - 1
        if start is not None and (is_open or is_last):
            end = index - 1 if is_open else index
            if end - start + 1 >= min_closed_frames:
                segment = values[start : end + 1]
                peak_offset = int(np.argmin(segment))
                peak_frame = start + peak_offset
                open_left = values[start - 1] if start > 0 else values[start]
                open_right = values[end + 1] if end + 1 < values.size else values[end]
                peak = float(segment[peak_offset])
                opening_frames = max(end - peak_frame + 1, 1)
                opening_seconds = opening_frames / max(float(fps), 1e-8)
                events.append(
                    BlinkEvent(
                        start_frame=start,
                        end_frame=end,
                        peak_frame=peak_frame,
                        duration_sec=(end - start + 1) / max(float(fps), 1e-8),
                        amplitude=max(open_left, open_right) - peak,
                        mean_closed_ear=float(np.mean(segment)),
                        velocity=float((open_right - peak) / max(opening_seconds, 1e-8)),
                    )
                )
            start = None
    return events


def summarize_eye_series(
    ear_values: Iterable[float],
    fps: float,
    total_frames: int,
    face_detected_frames: int,
    closed_threshold: float = 0.2,
) -> dict[str, float]:
    values = np.asarray(list(ear_values), dtype=float)
    valid = values[~np.isnan(values)]
    events = detect_blink_events_from_ear(valid, fps=fps, closed_threshold=closed_threshold)
    duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
    closed_frames = int(np.sum(valid < closed_threshold)) if valid.size else 0

    durations = np.asarray([event.duration_sec for event in events], dtype=float)
    amplitudes = np.asarray([event.amplitude for event in events], dtype=float)

    return {
        "fps": float(fps),
        "video_duration_sec": float(duration),
        "total_frames": int(total_frames),
        "face_detected_frames": int(face_detected_frames),
        "face_detection_rate": float(face_detected_frames / total_frames) if total_frames else 0.0,
        "mean_ear": float(np.mean(valid)) if valid.size else float("nan"),
        "std_ear": float(np.std(valid)) if valid.size else float("nan"),
        "min_ear": float(np.min(valid)) if valid.size else float("nan"),
        "perclos": float(closed_frames / valid.size) if valid.size else 0.0,
        "num_blinks": int(len(events)),
        "blink_rate_per_min": float(len(events) / duration * 60.0) if duration > 0 else 0.0,
        "mean_blink_duration": float(np.mean(durations)) if durations.size else 0.0,
        "max_blink_duration": float(np.max(durations)) if durations.size else 0.0,
        "mean_blink_amplitude": float(np.mean(amplitudes)) if amplitudes.size else 0.0,
    }


def write_blink_events(events: Iterable[BlinkEvent], output_path: str | Path) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(event) for event in events])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def extract_video_features(
    video_path: str | Path,
    shape_predictor_path: str | Path,
    *,
    closed_threshold: float = 0.2,
    resize_width: int = 450,
    max_frames: int | None = None,
) -> tuple[dict[str, float], list[BlinkEvent]]:
    """Extract headless EAR/blink features from one video."""
    try:
        import cv2
        import dlib
        from imutils import face_utils
        import imutils
    except ImportError as exc:
        raise RuntimeError("Video feature extraction requires opencv-python-headless, dlib, and imutils.") from exc

    video = Path(video_path)
    predictor_file = Path(shape_predictor_path)
    if not video.is_file():
        raise FileNotFoundError(f"Video does not exist: {video}")
    if not predictor_file.is_file():
        raise FileNotFoundError(f"Shape predictor does not exist: {predictor_file}")

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_file))
    left_start, left_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    right_start, right_end = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    ears: list[float] = []
    total_frames = 0
    face_detected_frames = 0

    while True:
        grabbed, frame = capture.read()
        if not grabbed:
            break
        total_frames += 1
        if max_frames is not None and total_frames > max_frames:
            break

        frame = imutils.resize(frame, width=resize_width)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)
        if len(rects) == 0:
            ears.append(float("nan"))
            continue

        face_detected_frames += 1
        shape = predictor(gray, rects[0])
        points = face_utils.shape_to_np(shape)
        left_ear = eye_aspect_ratio(points[left_start:left_end])
        right_ear = eye_aspect_ratio(points[right_start:right_end])
        ears.append(float(np.nanmean([left_ear, right_ear])))

    capture.release()
    summary = summarize_eye_series(
        ears,
        fps=fps,
        total_frames=total_frames,
        face_detected_frames=face_detected_frames,
        closed_threshold=closed_threshold,
    )
    events = detect_blink_events_from_ear([value for value in ears if not math.isnan(value)], fps=fps, closed_threshold=closed_threshold)
    return summary, events
