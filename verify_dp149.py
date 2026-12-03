import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.checkpoint_manager import CheckpointManager


class TestCheckpointManagerWave2Part1(unittest.TestCase):
    def test_lock_integrity_and_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp)
            integrity = mgr.verify_manifest_integrity()
            self.assertTrue(integrity["valid"])
            self.assertGreaterEqual(integrity["total_records"], 1)

            orphan = Path(tmp) / ".broutegpt" / "worktrees" / "dp-999"
            orphan.mkdir(parents=True, exist_ok=True)
            (orphan / "dummy.txt").write_text("stale", encoding="utf-8")

            removed = mgr.prune_stale_worktrees()
            self.assertIn(str(orphan.resolve()), removed)
            self.assertFalse(orphan.exists())


if __name__ == "__main__":
    unittest.main()

