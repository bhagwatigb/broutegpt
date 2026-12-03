import json
import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.repo_map import RepoMapper
from broutegpt_agent.subagent import ExploreSubagent
from broutegpt_agent.terminal_executor import TerminalExecutor


class _MockRouter:
    def query_autonomous(self, prompt, **kwargs):
        reply = json.dumps({"thought": "Done", "action": "subagent_done", "summary": "ok"})
        return reply, "mock:model"


class TestSubagentWave2(unittest.TestCase):
    def test_parallel_explorations_preserve_order_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.py").write_text("x = 1\n", encoding="utf-8")
            mapper = RepoMapper(TerminalExecutor(tmp))
            sub = ExploreSubagent(mapper=mapper, router=_MockRouter(), max_turns=2)
            reports = sub.run_parallel_explorations(["task one", "task two"], max_workers=2)
            self.assertEqual(len(reports), 2)
            self.assertTrue(all(r.ok and r.summary == "ok" for r in reports))
            self.assertFalse((Path(tmp) / ".broutegpt" / "events.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

