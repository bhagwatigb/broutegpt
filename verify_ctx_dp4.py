import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt import _estimate_text_tokens  # noqa: E402
from broutegpt_agent.condenser import RollingCondenser, compute_dynamic_token_budget  # noqa: E402
from broutegpt_agent.dp_orchestrator import DPOrchestrator, STEP_SYSTEM_PROMPT  # noqa: E402


class CaptureRouter:
    """Captures exact prompts, histories, and tiers sent by DPOrchestrator without network calls."""

    def __init__(self, script_steps: List[str]) -> None:
        self.router = None
        self.script_steps = list(script_steps)
        self.captured: List[Dict[str, Any]] = []
        self.call_log: List[Dict[str, Any]] = []

    def get_active_input_limit(self, tier: str = "smart") -> int:
        # Simulate a 1,048,576-token Gemini model that previously caused 243k blowup
        return 1048576

    def set_feedback_context(self, **kwargs: Any) -> None:
        pass

    def set_feedback_csv_path(self, path: Any) -> None:
        pass

    def set_task_scorer(self, scorer: Any) -> None:
        pass

    def record_step_progress(self, tier: str, model: str) -> int:
        return 1

    def query_autonomous(
        self,
        prompt: str,
        system_prompt: str = "",
        tier: str = "smart",
        temperature: float = 0.1,
        max_tokens: Any = None,
        history: Any = None,
        validator: Any = None,
        use_native_tools: bool = False,
        **kwargs: Any,
    ) -> tuple[str, str]:
        hist_list = history or []
        hist_tok = sum(_estimate_text_tokens(m.get("content", "")) for m in hist_list)
        prompt_tok = _estimate_text_tokens(prompt)
        sys_tok = _estimate_text_tokens(system_prompt)
        self.captured.append({
            "tier": tier,
            "use_native_tools": use_native_tools,
            "history_tokens": hist_tok,
            "prompt_tokens": prompt_tok,
            "system_tokens": sys_tok,
            "total_input_tokens": hist_tok + prompt_tok + sys_tok,
            "prompt": prompt,
        })

        # If called as Gear-2 deep mediator (use_native_tools=False), return valid Context Pack JSON
        if not use_native_tools and tier == "deep":
            pack = json.dumps({
                "targets": ["broutegpt_core/config.py"],
                "symbols": ["load_all_api_keys"],
                "plan": ["Fix verification script and call dp_complete"],
                "worker_prompt": "Ensure verify_dp127.py passes and call dp_complete.",
            })
            if validator:
                assert validator(pack) is None
            return pack, "gemini:gemini-2.5-pro-mediator"

        reply = self.script_steps.pop(0)
        if validator:
            err = validator(reply)
            assert err is None, f"Validator failed on scripted step: {err}"
        return reply, f"mock:{tier}-model"


def main() -> None:
    # 1. Verify compute_dynamic_token_budget caps 1M-context models strictly per tier
    speed_cap = compute_dynamic_token_budget(1048576, tier="speed")
    deep_cap = compute_dynamic_token_budget(1048576, tier="deep")
    print(f"[DP 4 | Tier Caps (1M model)] speed_history_cap={speed_cap:,} (<=6,000) | deep_history_cap={deep_cap:,} (<=16,000)")
    assert speed_cap <= 6000
    assert deep_cap <= 16000

    # 2. Feed > 3.1 MB of prior-DP events.jsonl history and test DPOrchestrator
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "broutegpt_core").mkdir(parents=True)
        (ws / "broutegpt_core" / "config.py").write_text(
            (ROOT / "broutegpt_core" / "config.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (ws / "broutegpt.py").write_text(
            (ROOT / "broutegpt.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        # Scripted execution:
        # Step 1 (deep, Gear 1): write_file verify_dp127.py -> sets has_written_code=True
        # Step 2 (speed, Gear 1): run_shell failing command -> failure #1
        # Step 3 (speed, Gear 1): run_shell failing command -> failure #2
        # Step 4 (speed, Gear 2 triggered because consecutive_failures==2!): write_file fixed verify_dp127.py + dp_complete
        scripted_actions = [
            json.dumps({
                "thought": "Writing initial verify_dp127.py.",
                "action": "write_file",
                "path": "verify_dp127.py",
                "content": "assert True\n",
            }),
            json.dumps({
                "thought": "Triggering simulated failure 1.",
                "action": "run_shell",
                "command": "python3 -c 'import sys; sys.exit(1)'",
            }),
            json.dumps({
                "thought": "Triggering simulated failure 2.",
                "action": "run_shell",
                "command": "python3 -c 'import sys; sys.exit(1)'",
            }),
            json.dumps({
                "thought": "Passing verify_dp127.py after Gear-2 escalation.",
                "actions": [
                    {"thought": "Running verify_dp127.py", "action": "run_shell", "command": "python3 verify_dp127.py"},
                    {"thought": "Completing DP 127", "action": "dp_complete", "summary": "DP 127 verified"},
                ],
            }),
        ]

        fake_router = CaptureRouter(scripted_actions)
        orch = DPOrchestrator(
            project_dir=ws,
            router=fake_router,
            max_steps_per_dp=6,
            auto_main_git=False,
        )

        # Seed 3.2 MB of noisy prior-DP events (DPs 101..126) into events.jsonl / stream
        big_chunk = "X" * 32000
        for prior_dp in range(101, 127):
            for j in range(4):
                orch.stream.append(
                    "observation",
                    f"Prior DP {prior_dp} observation {j}: {big_chunk}",
                    dp_index=prior_dp,
                )
        events_bytes = (ws / ".broutegpt" / "events.jsonl").stat().st_size
        assert events_bytes > 3_000_000, f"Expected >3MB events.jsonl, got {events_bytes}"

        # Direct condenser isolation check on active DP 127
        c_res = orch.condenser.compile_history(
            orch.stream,
            active_dp_index=127,
            router=fake_router,
            tier="speed",
        )
        assert c_res["estimated_tokens"] <= 6000, f"Condenser speed tokens too high: {c_res['estimated_tokens']}"

        dp_127 = {
            "id": 127,
            "title": "Audit config.py",
            "description": "Inspect load_all_api_keys in broutegpt_core/config.py",
            "deliverables": ["broutegpt_core/config.py", "verify_dp127.py"],
            "verification_criteria": "Assert config works",
        }
        result = orch._execute_single_dp(
            dp_127,
            goal="Upgrade BrouteGPT config module cleanly.",
            input_summary="No external inputs.",
            verify_dp_ids=[127],
        )
        assert result["status"] == "verified"

        speed_calls = [c for c in fake_router.captured if c["use_native_tools"] and c["tier"] == "speed"]
        mediator_calls = [c for c in fake_router.captured if not c["use_native_tools"] and c["tier"] == "deep"]
        max_speed_total = max(c["total_input_tokens"] for c in speed_calls)

        print(
            f"[DP 4 | 3.2MB Isolation & Gear-2 Escalation] events_mb={events_bytes / 1e6:.2f}MB | "
            f"speed_calls={len(speed_calls)} | max_speed_input_tokens={max_speed_total:,} (<10,000) | "
            f"gear2_mediator_calls={len(mediator_calls)}"
        )
        assert max_speed_total < 10000, f"Expected speed total input < 10,000 tokens, got {max_speed_total}"
        assert len(mediator_calls) == 1, f"Expected 1 Gear-2 mediator call after 2 failures, got {len(mediator_calls)}"
        assert "ContextGear: 2" in speed_calls[-1]["prompt"], "Expected Step 4 prompt to use Gear 2"

    print("\nDP 4 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

