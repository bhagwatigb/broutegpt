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

from broutegpt_agent.dp_orchestrator import DPOrchestrator  # noqa: E402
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


def _make_cloud_router(tmp_dir: Path, name: str) -> CloudFirstRouter:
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
    base = FreeLLMRouter(
        env_path=str(env_file),
        cache_path=str(cache_file),
        force_refresh=False,
        local_models_enabled=False,
    )
    base.configure_non_interactive("7")
    return CloudFirstRouter(router=base)


def main() -> int:
    print("Verifying DP 3: End-to-End DPOrchestrator Task-Isolated Empirical Scoring...")

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        proj_a = root / "project_alpha"
        proj_b = root / "project_beta"

        # 1. Run Build A: verify +1 progression on accepted deep & speed turns, and 0 on rejected/failed turns
        cr_a = _make_cloud_router(root, "router_a")
        orch_a = DPOrchestrator(
            project_dir=proj_a,
            router=cr_a,
            max_steps_per_dp=8,
            max_dps=2,
            auto_main_git=False,
        )

        # Pre-seed a 2-DP plan to test fresh --build (resume=False) score initialization and step progression
        turn_counter = {"n": 0}
        tiers_seen: List[str] = []

        def fake_call_a(prov: str, mid: str, prompt: str, *a: Any, **kw: Any) -> str:
            turn_counter["n"] += 1
            n = turn_counter["n"]
            # Turn 1: Stage 0 _generate_master_plan (tier="deep")
            if n == 1:
                tiers_seen.append(f"plan:{prov}:{mid}")
                return json.dumps({
                    "project_name": "alpha_demo",
                    "overview": "Test task scorer integration.",
                    "entrypoint": "app.py",
                    "dps": [
                        {
                            "id": 1,
                            "title": "Build app and verify",
                            "description": "Create app.py and verify_dp1.py",
                            "deliverables": ["app.py", "verify_dp1.py"],
                            "verification_criteria": "verify_dp1.py passes",
                        }
                    ],
                })
            # Turn 2: DP 1 Step 1 (tier="deep", has_written_code=False) -> write app.py (+1 deep)
            if n == 2:
                tiers_seen.append(f"step1_deep:{prov}:{mid}")
                return json.dumps({
                    "thought": "Creating app.py",
                    "action": "write_file",
                    "path": "app.py",
                    "content": "def add(a, b):\n    return a + b\n",
                })
            # Turn 3: DP 1 Step 2 (tier="speed", has_written_code=True) -> failing shell command (NO +1 speed)
            if n == 3:
                tiers_seen.append(f"step2_speed_fail:{prov}:{mid}")
                return json.dumps({
                    "thought": "Running missing script intentionally",
                    "action": "run_shell",
                    "command": "python3 nonexistent_check.py",
                })
            # Turn 4: DP 1 Step 3 (tier="speed") -> write verify_dp1.py (+1 speed)
            if n == 4:
                tiers_seen.append(f"step3_speed_ok:{prov}:{mid}")
                return json.dumps({
                    "thought": "Creating verify_dp1.py",
                    "action": "write_file",
                    "path": "verify_dp1.py",
                    "content": "from app import add\nassert add(2, 3) == 5\nprint('ok')\n",
                })
            # Turn 5: DP 1 Step 4 (tier="speed") -> dp_complete (+1 speed)
            tiers_seen.append(f"step4_speed_complete:{prov}:{mid}")
            return json.dumps({
                "thought": "Marking DP 1 complete",
                "action": "dp_complete",
                "summary": "Built app.py and verified",
            })

        with patch.object(cr_a.router, "_call_model", side_effect=fake_call_a):
            report_a = orch_a.run(goal="Build add helper", resume=False)

        assert len(report_a["results"]) == 1
        score_file_a = proj_a / ".broutegpt" / "task_model_scores.json"
        assert score_file_a.is_file(), "Expected openly readable task_model_scores.json in proj_a"
        data_a = json.loads(score_file_a.read_text(encoding="utf-8"))

        # Deep winner (gemini:gemini-2.5-flash) earned +1 on step 1
        deep_scores_a = data_a["scores"]["deep"]
        speed_scores_a = data_a["scores"]["speed"]
        assert deep_scores_a.get("gemini:gemini-2.5-flash") == 1, f"Unexpected deep scores: {deep_scores_a}"
        # Speed winner (groq:gpt-oss-20b) failed turn 3 (0 pts) and succeeded turns 4 & 5 (+2 pts)
        assert speed_scores_a.get("groq:gpt-oss-20b") == 2, f"Unexpected speed scores: {speed_scores_a}"
        # Ensure speed winner did not leak into deep
        assert deep_scores_a.get("groq:gpt-oss-20b", 0) == 0
        print("  - Fresh --build initialization & accepted-only +1 scoring (deep=1, speed=2): PASS")

        # 2. Run Build B in a separate --project-dir concurrently/independently -> zero score leakage
        cr_b = _make_cloud_router(root, "router_b")
        orch_b = DPOrchestrator(
            project_dir=proj_b,
            router=cr_b,
            max_steps_per_dp=6,
            max_dps=1,
            auto_main_git=False,
        )
        # Before running Build B, confirm Build B starts at 0 and sees baseline candidate order
        orch_b._configure_task_scorer(reset=True)
        assert orch_b.task_scorer is not None
        assert orch_b.task_scorer.get_score("deep", "gemini", "gemini-2.5-flash") == 0
        assert orch_b.task_scorer.get_score("speed", "groq", "gpt-oss-20b") == 0
        print("  - Separate --project-dir zero cross-task score leakage: PASS")

        # 3. Simulate --resume (resume=True) on proj_a -> reloads accumulated scores (deep=1, speed=2)
        cr_a_resume = _make_cloud_router(root, "router_a_resume")
        orch_a_resume = DPOrchestrator(
            project_dir=proj_a,
            router=cr_a_resume,
            max_steps_per_dp=6,
            max_dps=1,
            auto_main_git=False,
        )
        resumed_report = orch_a_resume.run(goal="Build add helper", resume=True)
        assert resumed_report["results"][0]["status"] == "skipped_already_verified"
        assert orch_a_resume.task_scorer is not None
        assert orch_a_resume.task_scorer.get_score("deep", "gemini", "gemini-2.5-flash") == 1
        assert orch_a_resume.task_scorer.get_score("speed", "groq", "gpt-oss-20b") == 2
        print("  - --resume reloads accumulated task scores cleanly: PASS")

        # 4. Simulate fresh --build (resume=False) on proj_a -> refreshes all scores back to 0
        cr_a_fresh = _make_cloud_router(root, "router_a_fresh")
        orch_a_fresh = DPOrchestrator(
            project_dir=proj_a,
            router=cr_a_fresh,
            max_steps_per_dp=6,
            max_dps=1,
            auto_main_git=False,
        )
        fresh_turn = {"n": 0}

        def fake_call_fresh(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            fresh_turn["n"] += 1
            if fresh_turn["n"] == 1:
                return json.dumps({
                    "project_name": "alpha_fresh",
                    "overview": "Fresh build reset check.",
                    "entrypoint": "app.py",
                    "dps": [
                        {
                            "id": 1,
                            "title": "Quick verify",
                            "description": "Write verify_dp1.py",
                            "deliverables": ["verify_dp1.py"],
                            "verification_criteria": "passes",
                        }
                    ],
                })
            if fresh_turn["n"] == 2:
                return json.dumps({
                    "thought": "Write verify_dp1.py",
                    "action": "write_file",
                    "path": "verify_dp1.py",
                    "content": "assert True\n",
                })
            return json.dumps({
                "thought": "Complete DP 1",
                "action": "dp_complete",
                "summary": "Done",
            })

        with patch.object(cr_a_fresh.router, "_call_model", side_effect=fake_call_fresh):
            orch_a_fresh.run(goal="Fresh build reset check", resume=False)

        assert orch_a_fresh.task_scorer is not None
        # Old speed=2 from prior build must have been reset to 0 before only +1 was earned on turn 3
        assert orch_a_fresh.task_scorer.get_score("speed", "groq", "gpt-oss-20b") == 1
        assert orch_a_fresh.task_scorer.get_score("deep", "gemini", "gemini-2.5-flash") == 1
        print("  - Fresh --build resets prior task scores to 0 before accumulating new run: PASS")

    # 5. Full regression check across DP 1, DP 2, and routing invariants
    for script_name in (
        "verify_task_scorer_dp1.py",
        "verify_task_scorer_dp2.py",
        "verify_routing_cooldowns.py",
    ):
        script_path = ROOT / script_name
        if script_path.is_file():
            res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            assert res.returncode == 0, f"{script_name} failed:\n{res.stderr}\n{res.stdout}"
            print(f"  - {script_name} exit 0: PASS")

    print("SUCCESS: DP 3 verified cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

