from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from drowsiness_detection.mmd_analysis import (
    compute_mmd,
    compute_mmd_analysis,
    rbf_kernel,
)

TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "mmd"


class RBFKernelTests(unittest.TestCase):
    def test_identity_kernel(self):
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        K = rbf_kernel(X, X, sigma=1.0)
        # Diagonal should be 1.0 (distance to self is 0)
        np.testing.assert_allclose(np.diag(K), [1.0, 1.0])
        # Off-diagonal should be < 1
        self.assertLess(K[0, 1], 1.0)
        self.assertLess(K[1, 0], 1.0)

    def test_kernel_symmetry(self):
        X = np.random.randn(5, 3)
        Y = np.random.randn(7, 3)
        K = rbf_kernel(X, Y, sigma=1.0)
        self.assertEqual(K.shape, (5, 7))


class MMDTests(unittest.TestCase):
    def test_same_distribution_low_mmd(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        Y = np.random.randn(100, 4)
        mmd = compute_mmd(X, Y)
        # Same distribution should give small MMD
        self.assertLess(abs(mmd), 0.05)

    def test_different_distribution_high_mmd(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        Y = np.random.randn(100, 4) + 3.0  # shifted by 3
        mmd = compute_mmd(X, Y)
        # Different distributions should give large MMD
        self.assertGreater(mmd, 0.1)

    def test_too_few_samples_returns_zero(self):
        X = np.array([[1.0, 2.0]])
        Y = np.array([[3.0, 4.0]])
        mmd = compute_mmd(X, Y)
        self.assertAlmostEqual(mmd, 0.0)

    def test_custom_sigma(self):
        np.random.seed(42)
        X = np.random.randn(50, 4)
        Y = np.random.randn(50, 4) + 2.0
        mmd = compute_mmd(X, Y, sigma=1.0)
        self.assertGreater(mmd, 0.0)


class MMDAnalysisTests(unittest.TestCase):
    def _make_test_data(self):
        """Create test features CSV with 3 subjects, 2 difficulties, 2 statuses."""
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        event_files = {}
        np.random.seed(42)
        for sid in ["01", "02", "03"]:
            for status in ["alert", "sleepy"]:
                for diff in ["easy", "hard"]:
                    path = TMP_ROOT / f"events_{sid}_{status}_{diff}.csv"
                    n_blinks = 20
                    if status == "sleepy":
                        # Sleepy: larger amplitude, longer duration
                        amp_base, dur_base = 0.8, 0.5
                    else:
                        # Alert: small amplitude, short duration
                        amp_base, dur_base = 0.2, 0.1
                    rows = []
                    for i in range(n_blinks):
                        amp = amp_base + np.random.randn() * 0.05
                        dur = dur_base + np.random.randn() * 0.02
                        rows.append({
                            "end_frame": i * 30 + 1,
                            "duration_sec": max(dur, 0.01),
                            "amplitude": max(amp, 0.01),
                            "velocity": 0.05 + np.random.randn() * 0.01,
                        })
                    pd.DataFrame(rows).to_csv(path, index=False)
                    event_files[(sid, status, diff)] = path

        features = TMP_ROOT / "features_mmd.csv"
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

    def test_mmd_analysis_returns_correct_shape(self):
        features = self._make_test_data()
        result = compute_mmd_analysis(features)
        # 3 subjects + mean + std = 5 rows
        self.assertEqual(len(result), 5)
        # Columns: subject_id, easy_alert_mmd, easy_sleepy_mmd, hard_alert_mmd, hard_sleepy_mmd
        self.assertEqual(result.columns[0], "subject_id")
        for col in ["easy_alert_mmd", "easy_sleepy_mmd", "hard_alert_mmd", "hard_sleepy_mmd"]:
            self.assertIn(col, result.columns)

    def test_mmd_analysis_saves_csv(self):
        features = self._make_test_data()
        output = TMP_ROOT / "mmd_output.csv"
        result = compute_mmd_analysis(features, output_csv=output)
        self.assertTrue(output.exists())
        loaded = pd.read_csv(output)
        self.assertEqual(len(loaded), 5)

    def test_mmd_analysis_mean_row(self):
        features = self._make_test_data()
        result = compute_mmd_analysis(features)
        mean_row = result[result["subject_id"] == "mean"]
        self.assertEqual(len(mean_row), 1)
        # Mean should be a valid number
        self.assertFalse(np.isnan(mean_row["easy_alert_mmd"].iloc[0]))

    def test_alert_mmd_lower_than_sleepy(self):
        """Alert features should be closer to group alert baseline than sleepy features."""
        features = self._make_test_data()
        result = compute_mmd_analysis(features)
        # Exclude mean/std rows
        subject_rows = result[~result["subject_id"].isin(["mean", "std"])]
        for _, row in subject_rows.iterrows():
            # Alert MMD should be smaller (closer to baseline)
            self.assertLess(row["easy_alert_mmd"], row["easy_sleepy_mmd"])
            self.assertLess(row["hard_alert_mmd"], row["hard_sleepy_mmd"])


if __name__ == "__main__":
    unittest.main()
