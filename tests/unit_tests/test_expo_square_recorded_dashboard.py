"""Contract tests for recorded EXPO Square metrics and safe video paths."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from toolkits.expo_square_dashboard import load_recorded_evaluation, get_recorded_video


class ExpoRecordedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "recorded_evaluation_100"
        (self.out / "videos").mkdir(parents=True)
        (self.out / "videos/episode_001.mp4").write_bytes(b"test-mp4")
        (self.out / "videos/episode_002.mp4").write_bytes(b"test-mp4")
        self.summary = {
            "algorithm": "EXPO", "benchmark": "Robomimic", "task": "Square",
            "checkpoint_step": 500000, "training_seed": 3, "evaluation_seed_start": 10000,
            "episodes": 2, "success_rate": 0.5, "native_success_rate": 0.5,
            "mean_return": 0.5, "mean_length": 80, "camera": "agentview",
        }
        (self.out / "summary.json").write_text(json.dumps(self.summary))
        self.rows = [
            {"episode": 1, "seed": 10000, "return": 1, "length": 70,
             "success": 1, "native_success": 1, "video": "videos/episode_001.mp4"},
            {"episode": 2, "seed": 10001, "return": 0, "length": 90,
             "success": 0, "native_success": 0, "video": "videos/episode_002.mp4"},
        ]
        self.write_rows()

    def write_rows(self):
        with (self.out / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

    def test_read_complete_recording(self):
        data = load_recorded_evaluation(self.root)
        self.assertTrue(data["available"])
        self.assertEqual(data["episodes"], 2)
        self.assertEqual(data["successes"], 1)
        self.assertEqual(data["episode_rows"][1]["video_url"], "/media/expo/2")
        self.assertEqual(get_recorded_video(1, self.root).name, "episode_001.mp4")
        self.assertIsNone(get_recorded_video(3, self.root))

    def test_reject_mismatched_video(self):
        self.rows[0]["video"] = "../secrets.mp4"
        self.write_rows()
        with self.assertRaises(ValueError):
            load_recorded_evaluation(self.root)

    def test_reject_missing_video(self):
        (self.out / "videos/episode_002.mp4").unlink()
        with self.assertRaises(ValueError):
            load_recorded_evaluation(self.root)

    def test_not_available_until_complete(self):
        (self.out / "summary.json").unlink()
        self.assertFalse(load_recorded_evaluation(self.root)["available"])


if __name__ == "__main__":
    unittest.main()
