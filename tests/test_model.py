from pathlib import Path
import importlib.util
import json
import unittest

import pandas as pd

from drowsiness_detection.model import train_classifier


TMP_ROOT = Path(__file__).resolve().parents[1] / "test_outputs" / "model"


class ModelTests(unittest.TestCase):
    def test_train_classifier_requires_torch_when_dependency_is_missing(self):
        if importlib.util.find_spec("torch") is not None:
            self.skipTest("torch is installed; dependency error path is not active")
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        features_path = TMP_ROOT / "features_missing_torch.csv"
        pd.DataFrame(
            [
                {"subject_id": "01", "status": "alert", "label": 0, "fps": 10.0, "blink_events_path": "missing.csv"},
                {"subject_id": "02", "status": "sleepy", "label": 1, "fps": 10.0, "blink_events_path": "missing.csv"},
            ]
        ).to_csv(features_path, index=False)

        with self.assertRaisesRegex(RuntimeError, "requires PyTorch"):
            train_classifier(features_path, TMP_ROOT / "model.pt", TMP_ROOT / "metrics.json", num_epochs=1)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is not installed")
    def test_train_classifier_saves_hmslstm_checkpoint(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        # Create 3 subjects for 2-fold group-k-fold CV
        event_files = {}
        for sid, status in [("01", "alert"), ("02", "sleepy"), ("03", "alert")]:
            path = TMP_ROOT / f"events_{sid}_{status}.csv"
            pd.DataFrame(
                [{"end_frame": i * 10 + 1, "duration_sec": 0.10, "amplitude": 0.20, "velocity": 0.04} for i in range(5)]
            ).to_csv(path, index=False)
            event_files[(sid, status)] = path

        features_path = TMP_ROOT / "features_v3.csv"
        model_path = TMP_ROOT / "hmslstm_v3.pt"
        metrics_path = TMP_ROOT / "metrics_v3.json"
        pd.DataFrame(
            [
                {"subject_id": "01", "status": "alert", "label": 0, "fps": 10.0, "blink_events_path": str(event_files[("01", "alert")])},
                {"subject_id": "02", "status": "sleepy", "label": 1, "fps": 10.0, "blink_events_path": str(event_files[("02", "sleepy")])},
                {"subject_id": "03", "status": "alert", "label": 0, "fps": 10.0, "blink_events_path": str(event_files[("03", "alert")])},
            ]
        ).to_csv(features_path, index=False)

        metrics = train_classifier(
            features_path, model_path, metrics_path,
            window_size=3, stride=2, batch_size=2, num_epochs=2, normalize=False,
        )

        # Model and metrics files saved
        self.assertTrue(model_path.exists())
        self.assertTrue(metrics_path.exists())
        self.assertEqual(metrics["model"], "HMSLSTMRegressor")
        self.assertEqual(metrics["difficulty"], "all")

        # Fold metrics recorded with best_epoch
        self.assertIn("fold_metrics", metrics)
        self.assertGreaterEqual(len(metrics["fold_metrics"]), 1)
        for fm in metrics["fold_metrics"]:
            self.assertIn("fold", fm)
            self.assertIn("best_epoch", fm)
            self.assertIn("sequence_level", fm)
            seq = fm["sequence_level"]
            for key in ("accuracy", "precision", "recall", "f1", "auroc", "confusion_matrix", "support"):
                self.assertIn(key, seq)

        # CV summary has mean and std
        self.assertIn("cv_sequence_metrics", metrics)
        cv_seq = metrics["cv_sequence_metrics"]
        for k in ("accuracy", "precision", "recall", "f1", "auroc"):
            self.assertIn(k, cv_seq)
            self.assertIn("mean", cv_seq[k])
            self.assertIn("std", cv_seq[k])

        # Fold metrics CSV saved alongside model
        csv_path = model_path.parent / "fold_metrics.csv"
        self.assertTrue(csv_path.exists())
        csv_frame = pd.read_csv(csv_path)
        # Should have fold rows + mean + std
        self.assertGreaterEqual(len(csv_frame), 3)
        # Check fold="mean" row exists
        self.assertIn("mean", csv_frame["fold"].values)
        self.assertIn("std", csv_frame["fold"].values)


if __name__ == "__main__":
    unittest.main()
