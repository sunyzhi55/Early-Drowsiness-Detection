import importlib.util
import unittest

import numpy as np

from drowsiness_detection.metrics import (
    SCORE_THRESHOLD,
    _majority_vote,
    compute_sequence_metrics,
    compute_video_metrics,
    scores_to_binary,
    scores_to_probability,
)


class ScoresHelperTests(unittest.TestCase):
    def test_scores_to_binary_boundary(self):
        scores = np.array([0.0, 4.99, 5.0, 10.0])
        expected = np.array([0, 0, 1, 1], dtype=np.int64)
        np.testing.assert_array_equal(scores_to_binary(scores), expected)

    def test_scores_to_binary_2d(self):
        scores = np.array([[3.0], [7.0]])
        expected = np.array([0, 1], dtype=np.int64)
        np.testing.assert_array_equal(scores_to_binary(scores), expected)

    def test_scores_to_probability(self):
        scores = np.array([0.0, 5.0, 10.0, -1.0, 12.0])
        probs = scores_to_probability(scores)
        np.testing.assert_allclose(probs, [0.0, 0.5, 1.0, 0.0, 1.0])

    def test_threshold_constant(self):
        self.assertEqual(SCORE_THRESHOLD, 5.0)


@unittest.skipUnless(importlib.util.find_spec("torchmetrics") is not None, "torchmetrics not installed")
class SequenceMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        # alert sequences: score 0, sleepy sequences: score 10
        labels = np.array([0.0, 0.0, 10.0, 10.0])
        scores = np.array([1.0, 2.0, 8.0, 9.0])
        m = compute_sequence_metrics(labels, scores)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertAlmostEqual(m["auroc"], 1.0)
        self.assertEqual(m["support"], 4)
        # confusion matrix: [[TN, FP], [FN, TP]] = [[2, 0], [0, 2]]
        self.assertEqual(m["confusion_matrix"], [[2, 0], [0, 2]])

    def test_all_wrong(self):
        labels = np.array([0.0, 0.0, 10.0, 10.0])
        scores = np.array([8.0, 9.0, 1.0, 2.0])
        m = compute_sequence_metrics(labels, scores)
        self.assertAlmostEqual(m["accuracy"], 0.0)
        self.assertAlmostEqual(m["precision"], 0.0)
        self.assertAlmostEqual(m["recall"], 0.0)
        self.assertAlmostEqual(m["f1"], 0.0)
        # [[TN, FP], [FN, TP]] = [[0, 2], [2, 0]]
        self.assertEqual(m["confusion_matrix"], [[0, 2], [2, 0]])

    def test_2d_input(self):
        labels = np.array([[0.0], [10.0]])
        scores = np.array([[2.0], [8.0]])
        m = compute_sequence_metrics(labels, scores)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertEqual(m["support"], 2)

    def test_single_class_all_alert(self):
        labels = np.array([0.0, 0.0, 0.0])
        scores = np.array([1.0, 2.0, 3.0])
        m = compute_sequence_metrics(labels, scores)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        # AUROC requires both classes; should gracefully return 0.0
        self.assertAlmostEqual(m["auroc"], 0.0)


@unittest.skipUnless(importlib.util.find_spec("torchmetrics") is not None, "torchmetrics not installed")
class VideoMetricsTests(unittest.TestCase):
    def test_perfect_video_level(self):
        labels = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
        scores = np.array([1.0, 2.0, 3.0, 7.0, 8.0, 9.0])
        video_ids = ["v1", "v1", "v1", "v2", "v2", "v2"]
        m = compute_video_metrics(labels, scores, video_ids)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertEqual(m["support"], 2)

    def test_empty_video_ids(self):
        m = compute_video_metrics(np.array([]), np.array([]), [])
        self.assertEqual(m, {})

    def test_video_majority_vote_misclassifies(self):
        # v1: 3 windows, scores [6, 7, 8] → binary [1, 1, 1] → majority=sleepy(1), true=alert(0) → wrong
        # v2: 2 windows, scores [1, 2] → binary [0, 0] → majority=alert(0), true=sleepy(1) → wrong
        labels = np.array([0.0, 0.0, 0.0, 10.0, 10.0])
        scores = np.array([6.0, 7.0, 8.0, 1.0, 2.0])
        video_ids = ["v1", "v1", "v1", "v2", "v2"]
        m = compute_video_metrics(labels, scores, video_ids)
        # Both videos misclassified → accuracy = 0
        self.assertAlmostEqual(m["accuracy"], 0.0)


class MajorityVoteTests(unittest.TestCase):
    def test_majority_vote_basic(self):
        labels = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
        scores = np.array([1.0, 2.0, 9.0, 8.0, 9.0, 1.0])
        video_ids = ["v1", "v1", "v1", "v2", "v2", "v2"]
        pred, truth = _majority_vote(labels, scores, video_ids)
        # v1: 2 alert (< 5), 1 sleepy (>= 5) → majority=alert(0)
        # v2: 2 sleepy (>= 5), 1 alert (< 5) → majority=sleepy(1)
        np.testing.assert_array_equal(pred, [0, 1])
        np.testing.assert_array_equal(truth, [0, 1])


if __name__ == "__main__":
    unittest.main()
