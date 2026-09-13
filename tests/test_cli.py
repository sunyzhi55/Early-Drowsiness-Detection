import subprocess
import sys
import unittest


class CliTests(unittest.TestCase):
    def test_cli_help_loads(self):
        result = subprocess.run(
            [sys.executable, "-m", "drowsiness_detection.cli", "--help"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0)
        self.assertIn("build-manifest", result.stdout)
        self.assertIn("predict", result.stdout)


if __name__ == "__main__":
    unittest.main()
