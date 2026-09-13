from pathlib import Path
import unittest

from drowsiness_detection.dataset import LABEL_MAP, discover_training_videos


TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "dataset"


class DatasetDiscoveryTests(unittest.TestCase):
    def test_discovers_only_training_videos_in_supported_status_folders(self):
        root = TMP_ROOT / "discovery" / "Data_original"
        wanted = [
            root / "01" / "alert" / "easy" / "training_video.mp4",
            root / "01" / "sleepy" / "hard" / "training_video.mp4",
            root / "02" / "alert" / "hard" / "training_video.mp4",
        ]
        ignored = [
            root / "01" / "alert" / "easy" / "calibrate.mp4",
            root / "01" / "result" / "easy" / "training_video.mp4",
            root / "01" / "sleepy" / "easy" / "other.mp4",
        ]
        for path in wanted + ignored:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"video")

        records = discover_training_videos(root)

        self.assertEqual(len(records), 3)
        self.assertEqual([record.subject_id for record in records], ["01", "01", "02"])
        self.assertEqual([record.status for record in records], ["alert", "sleepy", "alert"])
        self.assertEqual([record.difficulty for record in records], ["easy", "hard", "hard"])
        self.assertEqual([record.label for record in records], [LABEL_MAP["alert"], LABEL_MAP["sleepy"], LABEL_MAP["alert"]])

    def test_raises_when_root_does_not_exist(self):
        with self.assertRaises(FileNotFoundError):
            discover_training_videos(TMP_ROOT / "missing" / "does-not-exist")


if __name__ == "__main__":
    unittest.main()
