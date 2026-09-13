import unittest

from drowsiness_detection.model import make_group_folds


class CrossValidationTests(unittest.TestCase):
    def test_make_group_folds_keeps_same_subject_in_one_test_fold(self):
        video_ids = ["01", "01", "02", "02", "03", "03", "04", "04", "05", "05"]

        folds = make_group_folds(video_ids, n_splits=5)

        self.assertEqual(len(folds), 5)
        for train_idx, test_idx in folds:
            train_subjects = {video_ids[index] for index in train_idx}
            test_subjects = {video_ids[index] for index in test_idx}
            self.assertTrue(test_subjects)
            self.assertTrue(train_subjects.isdisjoint(test_subjects))
        self.assertEqual(sorted({video_ids[index] for _, test_idx in folds for index in test_idx}), ["01", "02", "03", "04", "05"])

    def test_make_group_folds_caps_split_count_to_group_count(self):
        folds = make_group_folds(["01", "01", "02"], n_splits=5)

        self.assertEqual(len(folds), 2)


if __name__ == "__main__":
    unittest.main()
