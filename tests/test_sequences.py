from pathlib import Path
import unittest

import pandas as pd

from drowsiness_detection.sequences import (
    _apply_subject_normalization,
    build_sequences_from_events,
    load_sequence_dataset,
)


TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "sequences"


class SequenceTests(unittest.TestCase):
    def test_build_sequences_from_events_pads_short_video(self):
        events = pd.DataFrame(
            [
                {"end_frame": 10, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.05},
                {"end_frame": 30, "duration_sec": 0.20, "amplitude": 0.30, "velocity": 0.06},
            ]
        )

        sequences = build_sequences_from_events(events, fps=10.0, window_size=4, stride=2)

        self.assertEqual(sequences.shape, (1, 4, 4))
        self.assertEqual(sequences[0, -2, 1], 0.20)
        self.assertEqual(sequences[0, -1, 2], 0.20)

    def test_load_sequence_dataset_reads_blink_event_paths(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        alert_events = TMP_ROOT / "alert.csv"
        sleepy_events = TMP_ROOT / "sleepy.csv"
        pd.DataFrame(
            [{"end_frame": i * 10 + 1, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04} for i in range(5)]
        ).to_csv(alert_events, index=False)
        pd.DataFrame(
            [{"end_frame": i * 10 + 1, "duration_sec": 0.30, "amplitude": 0.50, "velocity": 0.08} for i in range(5)]
        ).to_csv(sleepy_events, index=False)
        features = TMP_ROOT / "features.csv"
        pd.DataFrame(
            [
                {"subject_id": "01", "label": 0, "status": "alert", "fps": 10.0, "blink_events_path": str(alert_events)},
                {"subject_id": "02", "label": 1, "status": "sleepy", "fps": 10.0, "blink_events_path": str(sleepy_events)},
            ]
        ).to_csv(features, index=False)

        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=False)

        self.assertEqual(dataset.sequences.shape, (4, 3, 4))
        self.assertEqual(dataset.labels.shape, (4, 1))
        self.assertEqual(dataset.video_ids, ["01", "01", "02", "02"])
        # Labels are scaled by label_scale=10.0: CSV has 0/1, dataset has 0/10
        self.assertAlmostEqual(float(dataset.labels[-1, 0]), 10.0)
        self.assertAlmostEqual(float(dataset.labels[0, 0]), 0.0)
        self.assertFalse(dataset.normalized)

    def test_load_sequence_dataset_with_normalization(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        # Create alert events with distinct feature values for baseline
        alert_events = TMP_ROOT / "alert_norm.csv"
        pd.DataFrame(
            [
                {"end_frame": 10, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04},
                {"end_frame": 20, "duration_sec": 0.12, "amplitude": 0.22, "velocity": 0.05},
                {"end_frame": 30, "duration_sec": 0.14, "amplitude": 0.24, "velocity": 0.06},
                {"end_frame": 40, "duration_sec": 0.16, "amplitude": 0.26, "velocity": 0.07},
                {"end_frame": 50, "duration_sec": 0.18, "amplitude": 0.28, "velocity": 0.08},
                {"end_frame": 60, "duration_sec": 0.20, "amplitude": 0.30, "velocity": 0.09},
            ]
        ).to_csv(alert_events, index=False)
        sleepy_events = TMP_ROOT / "sleepy_norm.csv"
        pd.DataFrame(
            [
                {"end_frame": 10, "duration_sec": 0.30, "amplitude": 0.50, "velocity": 0.08},
                {"end_frame": 20, "duration_sec": 0.35, "amplitude": 0.55, "velocity": 0.09},
                {"end_frame": 30, "duration_sec": 0.40, "amplitude": 0.60, "velocity": 0.10},
                {"end_frame": 40, "duration_sec": 0.45, "amplitude": 0.65, "velocity": 0.11},
                {"end_frame": 50, "duration_sec": 0.50, "amplitude": 0.70, "velocity": 0.12},
            ]
        ).to_csv(sleepy_events, index=False)
        features = TMP_ROOT / "features_norm.csv"
        pd.DataFrame(
            [
                {"subject_id": "01", "label": 0, "status": "alert", "fps": 10.0, "blink_events_path": str(alert_events)},
                {"subject_id": "01", "label": 1, "status": "sleepy", "fps": 10.0, "blink_events_path": str(sleepy_events)},
            ]
        ).to_csv(features, index=False)

        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=True)

        self.assertTrue(dataset.normalized)
        self.assertEqual(dataset.sequences.shape[1], 3)
        self.assertEqual(dataset.sequences.shape[2], 4)
        # After normalization, values should be different from raw values
        # (z-scored relative to the alert baseline)


class DifficultyFilterTests(unittest.TestCase):
    def _make_features_csv(self):
        """Create a features CSV with easy and hard difficulty videos."""
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        easy_alert_events = TMP_ROOT / "easy_alert.csv"
        easy_sleepy_events = TMP_ROOT / "easy_sleepy.csv"
        hard_alert_events = TMP_ROOT / "hard_alert.csv"
        hard_sleepy_events = TMP_ROOT / "hard_sleepy.csv"
        for path in (easy_alert_events, easy_sleepy_events, hard_alert_events, hard_sleepy_events):
            pd.DataFrame(
                [{"end_frame": i * 10 + 1, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04} for i in range(5)]
            ).to_csv(path, index=False)
        features = TMP_ROOT / "features_difficulty.csv"
        pd.DataFrame(
            [
                {"subject_id": "01", "label": 0, "status": "alert", "difficulty": "easy", "fps": 10.0, "blink_events_path": str(easy_alert_events)},
                {"subject_id": "01", "label": 1, "status": "sleepy", "difficulty": "easy", "fps": 10.0, "blink_events_path": str(easy_sleepy_events)},
                {"subject_id": "02", "label": 0, "status": "alert", "difficulty": "hard", "fps": 10.0, "blink_events_path": str(hard_alert_events)},
                {"subject_id": "02", "label": 1, "status": "sleepy", "difficulty": "hard", "fps": 10.0, "blink_events_path": str(hard_sleepy_events)},
            ]
        ).to_csv(features, index=False)
        return features

    def test_difficulty_all_returns_all_videos(self):
        features = self._make_features_csv()
        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=False, difficulty="all")
        # 4 videos × 2 sequences each = 8 sequences
        self.assertEqual(dataset.sequences.shape[0], 8)

    def test_difficulty_easy_filters_correctly(self):
        features = self._make_features_csv()
        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=False, difficulty="easy")
        # Only easy videos: 2 videos × 2 sequences each = 4 sequences
        self.assertEqual(dataset.sequences.shape[0], 4)
        # Only subject 01
        self.assertTrue(all(vid == "01" for vid in dataset.video_ids))

    def test_difficulty_hard_filters_correctly(self):
        features = self._make_features_csv()
        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=False, difficulty="hard")
        # Only hard videos: 2 videos × 2 sequences each = 4 sequences
        self.assertEqual(dataset.sequences.shape[0], 4)
        # Only subject 02
        self.assertTrue(all(vid == "02" for vid in dataset.video_ids))

    def test_difficulty_nonexistent_raises_error(self):
        features = self._make_features_csv()
        with self.assertRaisesRegex(ValueError, "No videos found"):
            load_sequence_dataset(features, window_size=3, stride=2, normalize=False, difficulty="medium")

    def test_difficulty_ignored_when_column_missing(self):
        """When CSV has no difficulty column, filter is silently skipped."""
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        alert_events = TMP_ROOT / "alert_nodiff.csv"
        sleepy_events = TMP_ROOT / "sleepy_nodiff.csv"
        pd.DataFrame(
            [{"end_frame": i * 10 + 1, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04} for i in range(5)]
        ).to_csv(alert_events, index=False)
        pd.DataFrame(
            [{"end_frame": i * 10 + 1, "duration_sec": 0.30, "amplitude": 0.50, "velocity": 0.08} for i in range(5)]
        ).to_csv(sleepy_events, index=False)
        features = TMP_ROOT / "features_nodiff.csv"
        pd.DataFrame(
            [
                {"subject_id": "01", "label": 0, "status": "alert", "fps": 10.0, "blink_events_path": str(alert_events)},
                {"subject_id": "02", "label": 1, "status": "sleepy", "fps": 10.0, "blink_events_path": str(sleepy_events)},
            ]
        ).to_csv(features, index=False)
        # Should not raise even though difficulty="easy" is requested
        dataset = load_sequence_dataset(features, window_size=3, stride=2, normalize=False, difficulty="easy")
        self.assertEqual(dataset.sequences.shape[0], 4)


class NormalizationTests(unittest.TestCase):
    def test_apply_subject_normalization_transforms_features(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        alert_events = TMP_ROOT / "alert_normtest.csv"
        pd.DataFrame(
            [
                {"end_frame": 10, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04},
                {"end_frame": 20, "duration_sec": 0.20, "amplitude": 0.40, "velocity": 0.08},
                {"end_frame": 30, "duration_sec": 0.30, "amplitude": 0.60, "velocity": 0.12},
                {"end_frame": 40, "duration_sec": 0.40, "amplitude": 0.80, "velocity": 0.16},
                {"end_frame": 50, "duration_sec": 0.50, "amplitude": 1.00, "velocity": 0.20},
                {"end_frame": 60, "duration_sec": 0.60, "amplitude": 1.20, "velocity": 0.24},
            ]
        ).to_csv(alert_events, index=False)

        frame = pd.DataFrame(
            [{"subject_id": "01", "label": 0, "status": "alert", "fps": 10.0, "blink_events_path": str(alert_events)}]
        )

        # Read raw values BEFORE normalisation (the function overwrites the file)
        raw_amplitude = pd.read_csv(alert_events)["amplitude"].values.copy()

        normalized = _apply_subject_normalization(frame)

        # Read the normalized events and verify they differ from raw values
        events_after = pd.read_csv(normalized.iloc[0]["blink_events_path"])

        # The amplitude column should be different after normalization
        self.assertFalse(
            (events_after["amplitude"].values == raw_amplitude).all(),
            "Normalization should change amplitude values",
        )

    def test_normalization_skips_subject_without_alert(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        sleepy_events = TMP_ROOT / "sleepy_noalert.csv"
        pd.DataFrame(
            [{"end_frame": 10, "duration_sec": 0.30, "amplitude": 0.50, "velocity": 0.08} for _ in range(5)]
        ).to_csv(sleepy_events, index=False)

        frame = pd.DataFrame(
            [{"subject_id": "99", "label": 1, "status": "sleepy", "fps": 10.0, "blink_events_path": str(sleepy_events)}]
        )

        # Should not crash; events should remain unchanged
        normalized = _apply_subject_normalization(frame)
        events_after = pd.read_csv(normalized.iloc[0]["blink_events_path"])
        events_before = pd.read_csv(sleepy_events)
        pd.testing.assert_frame_equal(events_after, events_before)


if __name__ == "__main__":
    unittest.main()
