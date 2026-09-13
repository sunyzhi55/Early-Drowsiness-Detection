import importlib.util
import unittest


torch_available = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(torch_available, "torch is not installed")
class HMSLSTMTorchTests(unittest.TestCase):
    def test_model_forward_matches_original_regression_shape(self):
        import torch

        from drowsiness_detection.hmslstm_torch import HMSLSTMRegressor

        model = HMSLSTMRegressor(
            feature_size=4,
            step_size=5,
            pre_fc1_size=8,
            post_fc1_size_per_layer=4,
            embb_size=6,
            embb_size2=5,
            post_fc2_size=3,
            hstate_size=[7, 7],
            num_layers=2,
            dropout_p=0.0,
        )
        x = torch.randn(3, 5, 4)

        output, endpoints = model(x)

        self.assertEqual(tuple(output.shape), (3, 1))
        self.assertTrue(torch.all(output >= 0.0))
        self.assertTrue(torch.all(output <= 10.0))
        self.assertEqual(len(endpoints["mid_layers"]), 2)
        self.assertEqual(tuple(endpoints["post_fc1"].shape), (3, 8))


if __name__ == "__main__":
    unittest.main()
