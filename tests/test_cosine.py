from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from drowsiness_detection.cosine_analysis import (
    compute_cosine_analysis,
    cosine_similarity,
)

TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "cosine"


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([-1.0, 0.0, 0.0])
        self.assertAlmostEqual(cosine_similarity(a, b), -1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0)

    def test_zero_vector(self):
        a = np.array([1.0, 2.0])
        b = np.zeros(2)
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0)

    def test_proportional_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([2.0, 4.0, 6.0])
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)


class CosineAnalysisTests(unittest.TestCase):
    def _make_test_data(self):
        """Create test data with 3 subjects, clear alert/sleepy separation."""
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        event_files = {}
        np.random.seed(123)
        for sid in ["01", "02", "03"]:
            for status in ["alert", "sleepy"]:
                for diff in ["easy", "hard"]:
                    path = TMP_ROOT / f"events_{sid}_{status}_{diff}.csv"
                    n_blinks = 20
                    if status == "alert":
                        amp_base, dur_base, vel_base = 0.2, 0.1, 0.5
                    else:
                        amp_base, dur_base, vel_base = 0.8, 0.5, 0.15
                    rows = []
                    for i in range(n_blinks):
                        rows.append({
                            "end_frame": i * 30 + 1,
                            "duration_sec": max(dur_base + np.random.randn() * 0.02, 0.01),
                            "amplitude": max(amp_base + np.random.randn() * 0.03, 0.01),
                            "velocity": max(vel_base + np.random.randn() * 0.02, 0.01),
                        })
                    pd.DataFrame(rows).to_csv(path, index=False)
                    event_files[(sid, status, diff)] = path

        features = TMP_ROOT / "features_cosine.csv"
        rows = []
        for sid in ["01", "02", "03"]:
            for status in ["alert", "sleepy"]:
                for diff in ["easy", "hard"]:
                    rows.append({
                        "subject_id": sid,
                        "status": status,
                        "difficulty": diff,
                        "label": 0 if status == "alert" else 1,
                        "fps": 30.0,
                        "blink_events_path": str(event_files[(sid, status, diff)]),
                    })
        pd.DataFrame(rows).to_csv(features, index=False)
        return features

    def test_output_shape(self):
        features = self._make_test_data()
        result = compute_cosine_analysis(features)
        # 3 subjects + mean + std = 5 rows
        self.assertEqual(len(result), 5)
        expected_cols = [
            "easy_alert_internal_sim", "easy_alert_cross_sim",
            "easy_sleepy_internal_sim", "easy_sleepy_cross_sim",
            "hard_alert_internal_sim", "hard_alert_cross_sim",
            "hard_sleepy_internal_sim", "hard_sleepy_cross_sim",
        ]
        for col in expected_cols:
            self.assertIn(col, result.columns)

    def test_saves_csv(self):
        features = self._make_test_data()
        output = TMP_ROOT / "cosine_output.csv"
        result = compute_cosine_analysis(features, output_csv=output)
        self.assertTrue(output.exists())
        loaded = pd.read_csv(output)
        self.assertEqual(len(loaded), 5)

    def test_internal_higher_than_cross(self):
        """Same-status similarity should be higher than cross-status similarity."""
        features = self._make_test_data()
        result = compute_cosine_analysis(features)
        subject_rows = result[~result["subject_id"].isin(["mean", "std"])]
        for _, row in subject_rows.iterrows():
            # Alert internal > alert cross (person is more similar to group alert than to group sleepy)
            self.assertGreater(row["easy_alert_internal_sim"], row["easy_alert_cross_sim"])
            self.assertGreater(row["hard_alert_internal_sim"], row["hard_alert_cross_sim"])
            # Sleepy internal > sleepy cross
            self.assertGreater(row["easy_sleepy_internal_sim"], row["easy_sleepy_cross_sim"])
            self.assertGreater(row["hard_sleepy_internal_sim"], row["hard_sleepy_cross_sim"])

    def test_values_in_valid_range(self):
        """All cosine similarities should be in [-1, 1]."""
        features = self._make_test_data()
        result = compute_cosine_analysis(features)
        sim_cols = [c for c in result.columns if c.endswith("_sim")]
        for col in sim_cols:
            for val in result[col].dropna():
                self.assertGreaterEqual(val, -1.0)
                self.assertLessEqual(val, 1.0)

    def test_mean_row_computed(self):
        features = self._make_test_data()
        result = compute_cosine_analysis(features)
        mean_row = result[result["subject_id"] == "mean"]
        self.assertEqual(len(mean_row), 1)
        # Mean should be a valid number
        self.assertFalse(np.isnan(mean_row["easy_alert_internal_sim"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
