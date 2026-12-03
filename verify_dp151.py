import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.code_editor import CodeEditor
from broutegpt_agent.terminal_executor import TerminalExecutor


class TestCodeEditorWave2(unittest.TestCase):
    def test_atomic_write_and_transactional_batch_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ex = TerminalExecutor(tmp)
            ed = CodeEditor(ex, require_read_before_edit=False)

            out1 = ed.write_file("sample.py", "x = 1\ny = 2\n")
            self.assertTrue(out1.ok)

            bad = ed.batch_patch_file(
                "sample.py",
                [
                    {"search": "x = 1", "replace": "x = 10"},
                    {"search": "y = 2", "replace": "y = ("},
                ],
            )
            self.assertFalse(bad.ok)
            self.assertEqual((Path(tmp) / "sample.py").read_text(encoding="utf-8"), "x = 1\ny = 2\n")

            good = ed.batch_patch_file(
                "sample.py",
                [
                    {"search": "x = 1", "replace": "x = 10"},
                    {"search": "y = 2", "replace": "y = 20"},
                ],
            )
            self.assertTrue(good.ok)
            self.assertEqual((Path(tmp) / "sample.py").read_text(encoding="utf-8"), "x = 10\ny = 20\n")


if __name__ == "__main__":
    unittest.main()

