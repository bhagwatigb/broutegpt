import json
import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.hook_engine import HookEngine


class TestHookEngineWave2(unittest.TestCase):
    def test_timeout_json_decision_and_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / ".broutegpt"
            state.mkdir(parents=True, exist_ok=True)
            fake_secret = "AIza" + "1234567890abcdefghijklmnopqrstuvwxy"
            hooks_cfg = {
                "PreToolUse": [
                    {
                        "matcher": "slow_tool",
                        "command": "sleep 2",
                        "timeout_sec": 0.1,
                    },
                    {
                        "matcher": "block_tool",
                        "command": f"python3 -c 'import json; print(json.dumps({{\"decision\": \"block\", \"reason\": \"bad key {fake_secret}\"}}))'",
                    },
                ]
            }
            (state / "hooks.json").write_text(json.dumps(hooks_cfg), encoding="utf-8")

            eng = HookEngine(tmp)
            t_res = eng.dispatch("PreToolUse", {"tool": "slow_tool"})
            self.assertFalse(t_res.blocked)
            self.assertTrue(any("timed out" in w for w in t_res.warnings))

            b_res = eng.dispatch("PreToolUse", {"tool": "block_tool"})
            self.assertTrue(b_res.blocked)
            self.assertNotIn(fake_secret, b_res.block_reason)


if __name__ == "__main__":
    unittest.main()
import json
import tempfile
import unittest
from pathlib import Path
from broutegpt_agent.hook_engine import HookEngine


class TestHookEngineWave2(unittest.TestCase):
    def test_timeout_json_decision_and_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / ".broutegpt"
            state.mkdir(parents=True, exist_ok=True)
            fake_secret = "AIza" + "1234567890abcdefghijklmnop"
            hooks_cfg = {
                "PreToolUse": [
                    {
                        "matcher": "slow_tool",
                        "command": "sleep 2",
                        "timeout_sec": 0.1,
                    },
                    {
                        "matcher": "block_tool",
                        "command": f"python3 -c 'import json; print(json.dumps({{\"decision\": \"block\", \"reason\": \"bad key {fake_secret}\"}}))'",
                    },
                ]
            }
            (state / "hooks.json").write_text(json.dumps(hooks_cfg), encoding="utf-8")

            eng = HookEngine(tmp)
            t_res = eng.dispatch("PreToolUse", {"tool": "slow_tool"})
            self.assertFalse(t_res.blocked)
            self.assertTrue(any("timed out" in w for w in t_res.warnings))

            b_res = eng.dispatch("PreToolUse", {"tool": "block_tool"})
            self.assertTrue(b_res.blocked)
            self.assertNotIn(fake_secret, b_res.block_reason)


if __name__ == "__main__":
    unittest.main()

