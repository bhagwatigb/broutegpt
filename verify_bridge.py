import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestUniversalBrouteBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tmp.name) / "sample_project"
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.home_dir = Path(self.tmp.name) / "broutegpt_home"
        self.home_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic non-triggering test key built via runtime concatenation
        synth_key = "test_" + "unit_" + "bridge_" + "1234567890abcdef"
        (self.home_dir / ".env").write_text(f"GROQ_API_KEY={synth_key}\n", encoding="utf-8")

        cache_payload = {
            "groq": [
                {
                    "provider": "groq",
                    "id": "model-alpha",
                    "input_limit": 32768,
                    "output_limit": 8192,
                    "speed_tps": 150.0,
                },
                {
                    "provider": "groq",
                    "id": "model-beta",
                    "input_limit": 32768,
                    "output_limit": 8192,
                    "speed_tps": 120.0,
                },
            ],
        }
        (self.home_dir / ".free_models_cache.json").write_text(
            json.dumps(cache_payload, indent=2),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_top_level_imports_and_defaults(self):
        from broutegpt import UniversalBrouteBridge, create_bridge

        bridge = create_bridge(
            project_dir=self.project_dir,
            task_type="jgeebils_synthesis",
            broutegpt_home=self.home_dir,
        )
        self.assertIsInstance(bridge, UniversalBrouteBridge)
        self.assertEqual(bridge.timeout, 25)
        self.assertEqual(bridge.router.timeout, 25)
        self.assertFalse(bridge.local_models_enabled)
        self.assertFalse(bridge.router.local_models_enabled)

        diag = bridge.get_diagnostics()
        self.assertEqual(diag["timeout"], 25)
        self.assertFalse(diag["local_models_enabled"])
        self.assertEqual(diag["max_cooldown_seconds"], 20.0)
        self.assertEqual(diag["task_type"], "jgeebils_synthesis")

    def test_validator_rejection_triggers_reroute_and_updates_scores_and_csv(self):
        from broutegpt import create_bridge

        bridge = create_bridge(
            project_dir=self.project_dir,
            task_type="diagram_repair",
            broutegpt_home=self.home_dir,
        )

        # Ensure deterministic starting order: model-alpha first, model-beta second
        bridge.scorer.sync_models(
            {
                "deep": [("groq", "model-alpha"), ("groq", "model-beta")],
            }
        )
        initial_score_alpha = bridge.scorer.get_score("deep", "groq", "model-alpha")
        initial_score_beta = bridge.scorer.get_score("deep", "groq", "model-beta")

        call_sequence = []

        def fake_call_model(provider, model_id, prompt, *args, **kwargs):
            call_sequence.append((provider, model_id))
            if model_id == "model-alpha":
                return "BROKEN_TEX_OUTPUT_WITHOUT_CLOSING_DOLLAR"
            return "$$E = mc^2$$ valid output"

        def domain_validator(reply_text):
            if "BROKEN_TEX_OUTPUT" in reply_text:
                return "Unclosed LaTeX delimiter in output"
            return None

        with patch.object(bridge.router, "_call_model", side_effect=fake_call_model):
            reply, model_used = bridge.query(
                "Repair this equation",
                system_prompt="You are a LaTeX repair assistant.",
                temperature=0.1,
                max_tokens=1024,
                tier="deep",
                validator=domain_validator,
            )

        self.assertEqual(reply, "$$E = mc^2$$ valid output")
        self.assertEqual(model_used, "groq:model-beta")
        self.assertEqual(call_sequence, [("groq", "model-alpha"), ("groq", "model-beta")])

        # Verify TaskModelScorer rewarded model-beta and ranked it ahead of model-alpha
        new_score_alpha = bridge.scorer.get_score("deep", "groq", "model-alpha")
        new_score_beta = bridge.scorer.get_score("deep", "groq", "model-beta")
        self.assertGreaterEqual(new_score_alpha, 0)
        self.assertGreater(new_score_beta, initial_score_beta)

        ranked = bridge.scorer.rank_candidates(
            "deep",
            [("groq", "model-alpha"), ("groq", "model-beta")],
        )
        self.assertEqual(ranked[0], ("groq", "model-beta"))

        # Verify model_api_feedback.csv recorded both the validator rejection and the success
        self.assertTrue(bridge.feedback_csv_path.is_file())
        with open(bridge.feedback_csv_path, "r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreaterEqual(len(rows), 2)
        outcomes = [r.get("outcome") for r in rows]
        self.assertTrue(any(o in ("success", "success_after_reroute") for o in outcomes))
        self.assertTrue(any("error" in (o or "") for o in outcomes))

    def test_error_secret_redaction(self):
        from broutegpt import create_bridge

        bridge = create_bridge(
            project_dir=self.project_dir,
            task_type="redaction_check",
            broutegpt_home=self.home_dir,
        )
        leaked_secret = "AIza" + ("X" * 35)

        with patch.object(
            bridge.adapter,
            "query_autonomous",
            side_effect=RuntimeError(f"Upstream error with key={leaked_secret}"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                bridge.query("Hello")
            self.assertNotIn(leaked_secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)

