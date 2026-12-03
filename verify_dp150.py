
import tempfile
import unittest
from broutegpt_agent.checkpoint_manager import CheckpointManager


class TestCheckpointManagerWave2Part2(unittest.TestCase):
    def test_rollback_to_verified_dp_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp)
            summary = mgr.get_dp_checkpoint_summary()
            self.assertIn("verified_dp_ids", summary)
            self.assertGreaterEqual(summary["total_records"], 1)

            res = mgr.rollback_to_verified_dp(dp_id=149, scope="both")
            self.assertFalse(res["rolled_back"])
            self.assertEqual(res["scope"], "both")


if __name__ == "__main__":
    unittest.main()

