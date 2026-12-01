import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.dp_orchestrator import DPOrchestrator  # noqa: E402
from broutegpt_agent.router_adapter import CloudFirstRouter  # noqa: E402
from broutegpt_core.router import FreeLLMRouter, ProviderAPIError  # noqa: E402


TEST_CACHE: Dict[str, Any] = {
    "models_by_option": {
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


def _http_err(provider: str, model_id: str, code: int, body: str) -> ProviderAPIError:
    resp = requests.Response()
    resp.status_code = code
    resp.reason = "Error"
    resp._content = body.encode("utf-8")
    return ProviderAPIError(provider, model_id, f"https://api.example.test/{provider}?key=AIzaSySecretToken1234567890", resp)


def _make_router(tmp_dir: Path, name: str) -> CloudFirstRouter:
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
    print("Verifying Persistent Per-Project model_api_feedback.csv...")

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        proj = root / "demo_project"

        # Run 1 (--build): simulate 429 on candidate 1, 504 on candidate 2, and success on candidate 3
        cr1 = _make_router(root, "r1")
        orch1 = DPOrchestrator(project_dir=proj, router=cr1, max_steps_per_dp=6, max_dps=1, auto_main_git=False)

        turn = {"n": 0}

        def sim_run1(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            turn["n"] += 1
            if turn["n"] == 1:
                return json.dumps({
                    "project_name": "feedback_demo",
                    "overview": "Verify feedback CSV",
                    "entrypoint": "app.py",
                    "dps": [
                        {
                            "id": 1,
                            "title": "Create verify_dp1.py",
                            "description": "Write verify_dp1.py",
                            "deliverables": ["verify_dp1.py"],
                            "verification_criteria": "passes",
                        }
                    ],
                })
            if turn["n"] == 2:
                # Candidate 1 fails with 429 rate limit -> reroutes
                raise _http_err(prov, mid, 429, '{"error":"Rate limit exceeded"}')
            if turn["n"] == 3:
                # Candidate 2 fails with 504 gateway timeout -> reroutes
                raise _http_err(prov, mid, 504, '{"error":"Gateway Timeout"}')
            if turn["n"] == 4:
                # Candidate 3 succeeds on DP 1 Step 1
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

        with patch.object(cr1.router, "_call_model", side_effect=sim_run1):
            orch1.run(goal="Test feedback CSV", resume=False)

        csv_path = proj / ".broutegpt" / "model_api_feedback.csv"
        scores_path = proj / ".broutegpt" / "task_model_scores.json"
        assert csv_path.is_file(), "model_api_feedback.csv missing in .broutegpt/"
        assert scores_path.is_file(), "task_model_scores.json missing in .broutegpt/"

        with csv_path.open("r", encoding="utf-8") as f:
            rows_run1 = list(csv.DictReader(f))

        reroute_rows = [r for r in rows_run1 if r["outcome"] == "rerouted_error"]
        assert len(reroute_rows) == 2, f"Expected 2 rerouted_error rows, got {len(reroute_rows)}: {rows_run1}"
        assert reroute_rows[0]["http_status"] == "429"
        assert reroute_rows[0]["error_category"] == "rate_limit_429"
        assert reroute_rows[1]["http_status"] == "504"
        assert reroute_rows[1]["error_category"] == "gateway_timeout_504"
        assert int(reroute_rows[0]["input_tokens"]) > 0
        assert float(reroute_rows[0]["cumulative_reroute_time_sec"]) >= 0.0
        assert "AIzaSySecretToken" not in csv_path.read_text(encoding="utf-8"), "Secret leaked into CSV!"
        print("  - Silenced 429 & 504 reroute capture + input_tokens + latency + redaction: PASS")

        # Run 2 (fresh --build with resume=False): verify model_api_feedback.csv is NEVER deleted/truncated
        cr2 = _make_router(root, "r2")
        orch2 = DPOrchestrator(project_dir=proj, router=cr2, max_steps_per_dp=6, max_dps=1, auto_main_git=False)

        turn2 = {"n": 0}

        def sim_run2(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            turn2["n"] += 1
            if turn2["n"] == 1:
                return json.dumps({
                    "project_name": "feedback_demo_2",
                    "overview": "Second build run",
                    "entrypoint": "app.py",
                    "dps": [
                        {
                            "id": 1,
                            "title": "Second run check",
                            "description": "Write verify_dp1.py",
                            "deliverables": ["verify_dp1.py"],
                            "verification_criteria": "passes",
                        }
                    ],
                })
            if turn2["n"] == 2:
                raise _http_err(prov, mid, 403, '{"error":"Forbidden"}')
            if turn2["n"] == 3:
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

        with patch.object(cr2.router, "_call_model", side_effect=sim_run2):
            orch2.run(goal="Second build run", resume=False)

        with csv_path.open("r", encoding="utf-8") as f:
            rows_after_run2 = list(csv.DictReader(f))

        assert len(rows_after_run2) > len(rows_run1), (
            f"Expected append-only persistence across fresh --build runs, got {len(rows_after_run2)} vs {len(rows_run1)}"
        )
        statuses = {r["http_status"] for r in rows_after_run2 if r["http_status"]}
        assert {"429", "504", "403"}.issubset(statuses), f"Expected 429, 504, 403 preserved in CSV, got {statuses}"
        print("  - Append-only persistence across fresh --build runs (429, 504, 403 preserved): PASS")

    # Regression check across DP 1-3 scorer tests & routing invariants
    for script_name in (
        "verify_task_scorer_dp1.py",
        "verify_task_scorer_dp2.py",
        "verify_task_scorer_dp3.py",
        "verify_routing_cooldowns.py",
    ):
        script_path = ROOT / script_name
        if script_path.is_file():
            res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
            assert res.returncode == 0, f"{script_name} failed:\n{res.stderr}\n{res.stdout}"
            print(f"  - {script_name} exit 0: PASS")

    print("SUCCESS: Persistent model_api_feedback.csv verified cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

