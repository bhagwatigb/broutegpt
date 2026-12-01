import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.router_adapter import CloudFirstRouter  # noqa: E402
from broutegpt_agent.task_model_scorer import TaskModelScorer  # noqa: E402
from broutegpt_core.router import FreeLLMRouter  # noqa: E402


TEST_CACHE: Dict[str, Any] = {
    "models_by_option": {
        "1": [
            {
                "id": "qwen2.5-coder:7b",
                "provider": "ollama",
                "input_limit": 8192,
                "output_limit": 4096,
                "vision": False,
                "chat": True,
                "est_tps": 35.0,
            },
        ],
        "2": [
            {
                "id": "gemini-2.5-flash",
                "provider": "gemini",
                "input_limit": 1048576,
                "output_limit": 65536,
                "vision": True,
                "chat": True,
                "est_tps": 180.0,
            },
        ],
        "3": [
            {
                "id": "gpt-oss-20b",
                "provider": "groq",
                "input_limit": 131072,
                "output_limit": 32768,
                "vision": False,
                "chat": True,
                "est_tps": 260.0,
            },
        ],
        "4": [
            {
                "id": "particle-ai/particle-1:free",
                "provider": "openrouter",
                "input_limit": 524288,
                "output_limit": 65536,
                "vision": True,
                "chat": True,
                "est_tps": 60.0,
            },
        ],
    },
    "role_config": {
        "deep_synthesis": [
            {"provider": "gemini", "id": "gemini-2.5-flash"},
            {"provider": "openrouter", "id": "particle-ai/particle-1:free"},
            {"provider": "groq", "id": "gpt-oss-20b"},
        ],
    },
}


def _build_router(tmp_dir: Path, name: str) -> FreeLLMRouter:
    sub = tmp_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    env_file = sub / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=AIzaSyDummyTestKey123456\n"
        "GROQ_API_KEY=gsk_DummyTestKey123456\n"
        "OPENROUTER_API_KEY=sk-or-v1-DummyTestKey123456\n",
        encoding="utf-8",
    )
    cache_file = sub / ".free_models_cache.json"
    cache_file.write_text(json.dumps(TEST_CACHE, indent=2), encoding="utf-8")
    router = FreeLLMRouter(
        env_path=str(env_file),
        cache_path=str(cache_file),
        force_refresh=False,
        local_models_enabled=False,
    )
    router.configure_non_interactive("7")
    return router


def main() -> int:
    print("Verifying DP 2: CloudFirstRouter Task-Isolated Priority Routing & Role Separation...")

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        task_a = root / "task_alpha"
        task_b = root / "task_beta"
        task_a.mkdir()
        task_b.mkdir()

        catalog = {
            "deep": [
                ("gemini", "gemini-2.5-flash"),
                ("openrouter", "particle-ai/particle-1:free"),
                ("groq", "gpt-oss-20b"),
            ],
            "speed": [
                ("groq", "gpt-oss-20b"),
                ("gemini", "gemini-2.5-flash"),
                ("openrouter", "particle-ai/particle-1:free"),
            ],
        }

        scorer_a = TaskModelScorer(task_a, reset=True, models_by_tier=catalog)
        scorer_b = TaskModelScorer(task_b, reset=True, models_by_tier=catalog)

        cr_a = CloudFirstRouter(router=_build_router(root, "r_a"), task_scorer=scorer_a)
        cr_b = CloudFirstRouter(router=_build_router(root, "r_b"), task_scorer=scorer_b)

        # 1. Capture actual 0-score baseline order and verify Ollama disabled by default
        base_deep_a, _ = cr_a.get_cloud_candidates("plan", tier="deep")
        base_keys_a = [(m["provider"], m["id"]) for m in base_deep_a]
        assert len(base_keys_a) == 3, f"Expected 3 cloud candidates, got {base_keys_a}"
        assert cr_a.get_ollama_candidates() == [], "Local Ollama must remain disabled by default"
        print(f"  - Baseline 0-score tie order {base_keys_a} & Ollama disabled: PASS")

        # 2. Promote the 3rd-ranked model (+2) and 2nd-ranked model (+1) -> strict 2 -> 1 -> 0 order
        third_prov, third_mid = base_keys_a[2]
        second_prov, second_mid = base_keys_a[1]
        first_prov, first_mid = base_keys_a[0]

        cr_a.record_step_progress("deep", f"{second_prov}:{second_mid}")
        cr_a.record_step_progress("deep", f"{third_prov}:{third_mid}")
        cr_a.record_step_progress("deep", f"{third_prov}:{third_mid}")

        ranked_deep_a, _ = cr_a.get_cloud_candidates("plan", tier="deep")
        keys_deep_a = [(m["provider"], m["id"]) for m in ranked_deep_a]
        expected_promoted = [
            (third_prov, third_mid),
            (second_prov, second_mid),
            (first_prov, first_mid),
        ]
        assert keys_deep_a == expected_promoted, f"Expected {expected_promoted}, got {keys_deep_a}"

        # max_context shares the deep tier ranking
        ranked_max_ctx_a, _ = cr_a.get_cloud_candidates("plan", tier="max_context")
        assert [(m["provider"], m["id"]) for m in ranked_max_ctx_a] == expected_promoted
        print("  - Descending score routing (2 -> 1 -> 0) for deep/max_context: PASS")

        # 3. Verify zero cross-task score leakage into task_b
        ranked_deep_b, _ = cr_b.get_cloud_candidates("plan", tier="deep")
        keys_deep_b = [(m["provider"], m["id"]) for m in ranked_deep_b]
        assert keys_deep_b == base_keys_a, f"Cross-task leakage into task_b: {keys_deep_b}"
        print("  - Zero cross-task ranking leakage between task_a and task_b: PASS")

        # 4. Verify speed vs deep separation (speed +1 boosts speed/fast_debug only)
        base_speed_b, _ = cr_b.get_cloud_candidates("patch", tier="speed")
        speed_keys_b = [(m["provider"], m["id"]) for m in base_speed_b]
        last_sp_prov, last_sp_mid = speed_keys_b[-1]

        cr_b.record_step_progress("speed", f"{last_sp_prov}:{last_sp_mid}")
        ranked_speed_b, _ = cr_b.get_cloud_candidates("patch", tier="speed")
        ranked_fast_dbg_b, _ = cr_b.get_cloud_candidates("patch", tier="fast_debug")
        assert (ranked_speed_b[0]["provider"], ranked_speed_b[0]["id"]) == (last_sp_prov, last_sp_mid)
        assert (ranked_fast_dbg_b[0]["provider"], ranked_fast_dbg_b[0]["id"]) == (last_sp_prov, last_sp_mid)

        # task_b deep must remain unchanged
        ranked_deep_b_after, _ = cr_b.get_cloud_candidates("plan", tier="deep")
        assert [(m["provider"], m["id"]) for m in ranked_deep_b_after] == base_keys_a
        print("  - Role separation (speed/fast_debug vs deep/max_context): PASS")

        # 5. End-to-end query_autonomous fallback exclusion + priority rerouting
        task_c = root / "task_gamma"
        task_c.mkdir()
        scorer_c = TaskModelScorer(task_c, reset=True, models_by_tier=catalog)
        cr_c = CloudFirstRouter(router=_build_router(root, "r_c"), task_scorer=scorer_c)

        cand_order_c, _ = cr_c.get_cloud_candidates("step 1", tier="deep")
        c0 = (cand_order_c[0]["provider"], cand_order_c[0]["id"])
        c1 = (cand_order_c[1]["provider"], cand_order_c[1]["id"])
        c2 = (cand_order_c[2]["provider"], cand_order_c[2]["id"])

        def sim_fallbacks(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            if (prov, mid) == c0:
                raise TimeoutError("Simulated API timeout on candidate 1")
            if (prov, mid) == c1:
                return "INVALID_NON_JSON_OUTPUT"
            return '{"thought":"ok","action":"list_dir","path":"."}'

        def strict_json_validator(raw: str) -> str | None:
            return None if raw.strip().startswith("{") else "Expected JSON object"

        with patch.object(cr_c.router, "_call_model", side_effect=sim_fallbacks):
            _, winner1 = cr_c.query_autonomous(
                prompt="step 1",
                tier="deep",
                validator=strict_json_validator,
            )

        expected_winner = f"{c2[0]}:{c2[1]}"
        assert winner1 == expected_winner, f"Expected {expected_winner} after timeout+validator fail, got {winner1}"
        assert scorer_c.get_score("deep", c0[0], c0[1]) == 0
        assert scorer_c.get_score("deep", c1[0], c1[1]) == 0
        assert scorer_c.get_score("deep", c2[0], c2[1]) == 0

        # Award +1 only once step output is accepted
        new_score = cr_c.record_step_progress("deep", winner1)
        assert new_score == 1
        assert scorer_c.get_score("deep", c0[0], c0[1]) == 0
        assert scorer_c.get_score("deep", c1[0], c1[1]) == 0

        # Clear cooldowns and verify next query_autonomous call tries c2 FIRST
        cr_c.router._cooldown_until.clear()
        attempts_run2: List[str] = []

        def sim_second_turn(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            attempts_run2.append(f"{prov}:{mid}")
            return '{"thought":"step2","action":"list_dir","path":"."}'

        with patch.object(cr_c.router, "_call_model", side_effect=sim_second_turn):
            _, winner2 = cr_c.query_autonomous(
                prompt="step 2",
                tier="deep",
                validator=strict_json_validator,
            )

        assert attempts_run2 == [expected_winner], f"Expected {expected_winner} tried first on score=1, got {attempts_run2}"
        assert winner2 == expected_winner
        print("  - Failed/timed-out/validator-rejected exclusion & +1 priority promotion: PASS")

    # 6. Regression check on DP 1 and routing cooldown invariants
    for script_name in ("verify_task_scorer_dp1.py", "verify_routing_cooldowns.py"):
        script_path = ROOT / script_name
        if script_path.is_file():
            res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            assert res.returncode == 0, f"{script_name} failed:\n{res.stderr}\n{res.stdout}"
            print(f"  - {script_name} exit 0: PASS")

    print("SUCCESS: DP 2 verified cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

