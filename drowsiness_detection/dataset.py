from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List

import pandas as pd


LABEL_MAP = {"alert": 0, "sleepy": 1}
INVERSE_LABEL_MAP = {value: key for key, value in LABEL_MAP.items()}
SUPPORTED_DIFFICULTIES = {"easy", "hard"}


@dataclass(frozen=True)
class VideoRecord:
    subject_id: str
    status: str
    difficulty: str
    video_path: str
    label: int


def discover_training_videos(data_root: str | Path) -> List[VideoRecord]:
    """Discover `training_video.mp4` files in the custom dataset layout."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Data root is not a directory: {root}")

    records: list[VideoRecord] = []
    for subject_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for status in sorted(LABEL_MAP):
            status_dir = subject_dir / status
            if not status_dir.is_dir():
                continue
            for difficulty_dir in sorted(path for path in status_dir.iterdir() if path.is_dir()):
                difficulty = difficulty_dir.name.lower()
                if difficulty not in SUPPORTED_DIFFICULTIES:
                    continue
                video = difficulty_dir / "training_video.mp4"
                if video.is_file():
                    records.append(
                        VideoRecord(
                            subject_id=subject_dir.name,
                            status=status,
                            difficulty=difficulty,
                            video_path=str(video.resolve()),
                            label=LABEL_MAP[status],
                        )
                    )
    return records


def records_to_frame(records: Iterable[VideoRecord]) -> pd.DataFrame:
    return pd.DataFrame([asdict(record) for record in records])


def write_manifest(records: Iterable[VideoRecord], output_path: str | Path) -> pd.DataFrame:
    frame = records_to_frame(records)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
