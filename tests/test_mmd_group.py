from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from drowsiness_detection.mmd_group_analysis import compute_mmd_group_analysis

TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "mmd_group"


class MMDGroupAnalysisTests(unittest.TestCase):
    def _make_test_data(self):
        """Create test data with 3 subjects, clear alert/sleepy feature separation."""
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        event_files = {}
        np.random.seed(42)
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

        features = TMP_ROOT / "features_mmd_group.csv"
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
        result = compute_mmd_group_analysis(features)
        # 3 subjects + mean + std = 5 rows
        self.assertEqual(len(result), 5)
        expected_cols = [
            "easy_alert_internal_mmd", "easy_alert_cross_mmd",
            "easy_sleepy_internal_mmd", "easy_sleepy_cross_mmd",
            "hard_alert_internal_mmd", "hard_alert_cross_mmd",
            "hard_sleepy_internal_mmd", "hard_sleepy_cross_mmd",
        ]
        for col in expected_cols:
            self.assertIn(col, result.columns)

    def test_saves_csv(self):
        features = self._make_test_data()
        output = TMP_ROOT / "mmd_group_output.csv"
        result = compute_mmd_group_analysis(features, output_csv=output)
        self.assertTrue(output.exists())
        loaded = pd.read_csv(output)
        self.assertEqual(len(loaded), 5)

    def test_internal_mmd_lower_than_cross(self):
        """Same-status MMD should be smaller than cross-status MMD.

        Alert persons are closer to group alert than to group sleepy,
        and vice versa.
        """
        features = self._make_test_data()
        result = compute_mmd_group_analysis(features)
        subject_rows = result[~result["subject_id"].isin(["mean", "std"])]
        for _, row in subject_rows.iterrows():
            # Alert internal < alert cross
            self.assertLess(row["easy_alert_internal_mmd"], row["easy_alert_cross_mmd"])
            self.assertLess(row["hard_alert_internal_mmd"], row["hard_alert_cross_mmd"])
            # Sleepy internal < sleepy cross
            self.assertLess(row["easy_sleepy_internal_mmd"], row["easy_sleepy_cross_mmd"])
            self.assertLess(row["hard_sleepy_internal_mmd"], row["hard_sleepy_cross_mmd"])

    def test_mmd_values_non_negative(self):
        """MMD^2 values should be non-negative (unbiased estimator can be negative, but
        with well-separated distributions it should be positive)."""
        features = self._make_test_data()
        result = compute_mmd_group_analysis(features)
        mmd_cols = [c for c in result.columns if c.endswith("_mmd")]
        for col in mmd_cols:
            for val in result[col].dropna():
                # Cross MMD should be clearly positive for well-separated distributions
                if "cross" in col:
                    self.assertGreater(val, 0.0, f"{col} should be positive for separated distributions")

    def test_mean_and_std_rows(self):
        features = self._make_test_data()
        result = compute_mmd_group_analysis(features)
        self.assertEqual(result.iloc[-2]["subject_id"], "mean")
        self.assertEqual(result.iloc[-1]["subject_id"], "std")
        # Mean values should be valid numbers
        self.assertFalse(np.isnan(result.iloc[-2]["easy_alert_internal_mmd"]))
        self.assertFalse(np.isnan(result.iloc[-2]["easy_alert_cross_mmd"]))

    def test_missing_required_columns_raises(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        bad_csv = TMP_ROOT / "bad_features.csv"
        pd.DataFrame([{"subject_id": "01"}]).to_csv(bad_csv, index=False)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            compute_mmd_group_analysis(bad_csv)


if __name__ == "__main__":
    unittest.main()
