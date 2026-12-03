import json
import tempfile
import unittest
from broutegpt_agent.dp_orchestrator import DPOrchestrator


class _ExhaustRouter:
    def __init__(self):
        self.router = None
        self.call_log = []

    def query_autonomous(self, prompt, **kwargs):
        return json.dumps({"thought": "listing", "action": "list_dir", "path": "."}), "mock:model"


class TestOrchestratorRollbackWave2(unittest.TestCase):
    def test_exhausted_dp_triggers_rollback_to_verified_dp(self):
        with tempfile.TemporaryDirectory() as tmp:
            orch = DPOrchestrator(project_dir=tmp, router=_ExhaustRouter(), max_steps_per_dp=1, auto_main_git=False)
            dp = {"id": 157, "title": "Test rollback", "description": "desc", "deliverables": []}
            with self.assertRaises(RuntimeError) as ctx:
                orch._execute_single_dp(dp, goal="goal", input_summary="none")
            self.assertIn("rollback=", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

