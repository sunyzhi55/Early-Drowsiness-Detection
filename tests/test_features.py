import math
import unittest

from drowsiness_detection.features import (
    detect_blink_events_from_ear,
    eye_aspect_ratio,
    summarize_eye_series,
)


class FeatureTests(unittest.TestCase):
    def test_eye_aspect_ratio_uses_six_eye_landmarks(self):
        eye = [
            (0.0, 0.0),
            (1.0, 1.0),
            (2.0, 1.0),
            (4.0, 0.0),
            (2.0, -1.0),
            (1.0, -1.0),
        ]

        self.assertAlmostEqual(eye_aspect_ratio(eye), 0.5)

    def test_detect_blink_events_from_ear_finds_closed_runs(self):
        ears = [0.31, 0.30, 0.18, 0.14, 0.19, 0.29, 0.32, 0.17, 0.16, 0.33]

        events = detect_blink_events_from_ear(ears, fps=10.0, closed_threshold=0.2, min_closed_frames=2)

        self.assertEqual(len(events), 2)
        self.assertEqual((events[0].start_frame, events[0].end_frame, events[0].peak_frame), (2, 4, 3))
        self.assertAlmostEqual(events[0].duration_sec, 0.3)
        self.assertEqual((events[1].start_frame, events[1].end_frame, events[1].peak_frame), (7, 8, 8))

    def test_summarize_eye_series_is_stable_for_empty_or_short_series(self):
        empty = summarize_eye_series([], fps=30.0, total_frames=0, face_detected_frames=0)
        self.assertEqual(empty["num_blinks"], 0)
        self.assertEqual(empty["face_detection_rate"], 0.0)
        self.assertTrue(math.isnan(empty["mean_ear"]))

        summary = summarize_eye_series([0.3, 0.18, 0.17, 0.31], fps=2.0, total_frames=6, face_detected_frames=4)
        self.assertEqual(summary["num_blinks"], 1)
        self.assertAlmostEqual(summary["perclos"], 0.5)
        self.assertAlmostEqual(summary["face_detection_rate"], 4 / 6)


if __name__ == "__main__":
    unittest.main()
