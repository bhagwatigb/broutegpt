import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.input_inspector import InputInspector
from broutegpt_agent.repo_map import RepoMapper
from broutegpt_agent.terminal_executor import TerminalExecutor


class TestRepoMapAndInputInspectorWave2(unittest.TestCase):
    def test_find_symbol_references_and_input_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod_a.py").write_text("def target_fn(x):\n    return x + 1\n", encoding="utf-8")
            (root / "mod_b.py").write_text("from mod_a import target_fn\ny = target_fn(2)\n", encoding="utf-8")
            samples = root / "sample_inputs"
            samples.mkdir()
            (samples / "notes.md").write_text("hello world\n", encoding="utf-8")

            mapper = RepoMapper(TerminalExecutor(str(root)))
            refs = mapper.find_symbol_references("target_fn")
            self.assertGreaterEqual(len(refs), 2)

            inspector = InputInspector()
            summary = inspector.summarize_workspace_inputs(project_dir=str(root))
            self.assertEqual(summary["file_count"], 1)
            self.assertGreater(summary["total_bytes"], 0)


if __name__ == "__main__":
    unittest.main()

