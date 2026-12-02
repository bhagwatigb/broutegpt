import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.context_compiler import ContextCompiler  # noqa: E402


class MockDeepMediatorRouter:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def query_autonomous(
        self,
        prompt: str,
        system_prompt: str = "",
        tier: str = "smart",
        temperature: float = 0.1,
        max_tokens: int = 900,
        validator: Any = None,
        **kwargs: Any,
    ) -> tuple[str, str]:
        self.calls.append({
            "tier": tier,
            "prompt": prompt,
            "system_prompt": system_prompt,
        })
        pack = {
            "targets": ["broutegpt_core/config.py", "broutegpt_core/cli.py"],
            "symbols": ["load_all_api_keys", "redact_secret"],
            "plan": [
                "Inspect load_all_api_keys and redact_secret in broutegpt_core/config.py",
                "Verify re-export compatibility in broutegpt.py and broutegpt_core/cli.py",
            ],
            "worker_prompt": "Preserve backward-compatible load_all_api_keys signature while tightening secret redaction.",
        }
        raw = json.dumps(pack)
        if validator is not None:
            err = validator(raw)
            assert err is None, f"Mock mediator JSON failed validator: {err}"
        return raw, "gemini:gemini-2.5-pro-mock"


def main() -> None:
    cc = ContextCompiler(ROOT)

    # 1. Verify Gear-2 trigger conditions
    simple_dp = {
        "id": 128,
        "title": "Edit config.py",
        "description": "Update load_all_api_keys",
        "deliverables": ["broutegpt_core/config.py", "verify_dp128.py"],
    }
    esc_default, reason_default = cc.should_escalate_gear2(simple_dp, consecutive_failures=0)
    assert esc_default is False and reason_default == "gear1_fast_path"

    esc_stall, reason_stall = cc.should_escalate_gear2(simple_dp, consecutive_failures=2)
    assert esc_stall is True and "consecutive_failures=2" in reason_stall

    esc_sym, reason_sym = cc.should_escalate_gear2(simple_dp, need_symbols=["redact_secret"])
    assert esc_sym is True and reason_sym == "need_symbol_request"

    multi_dp = {
        "id": 200,
        "title": "Cross-module refactor",
        "description": "Coordinate config, cli, router, exporters",
        "deliverables": [
            "broutegpt_core/config.py",
            "broutegpt_core/cli.py",
            "broutegpt_core/router.py",
            "broutegpt_core/exporters.py",
            "verify_dp200.py",
        ],
    }
    esc_multi, reason_multi = cc.should_escalate_gear2(multi_dp, consecutive_failures=0)
    assert esc_multi is True and "multi_file_deliverables=4" in reason_multi
    print(f"[DP 3 | Trigger Gates] default={reason_default} | stall={reason_stall} | sym={reason_sym} | multi={reason_multi}")

    # 2. Verify Gear-2 mediator prompt budget (< 6,500 tok) and hydrated worker bundle (< 8,000 tok)
    mock_router = MockDeepMediatorRouter()
    res = cc.compile_dp_context(
        dp=simple_dp,
        router=mock_router,
        consecutive_failures=2,
        failure_note="AssertionError on redact_secret token masking",
        need_symbols=["redact_secret"],
    )

    assert res["gear"] == 2
    assert res["api_calls"] == 1
    assert len(mock_router.calls) == 1
    assert mock_router.calls[0]["tier"] == "deep"

    med_tok = res["mediator_input_tokens"]
    wrk_tok = res["estimated_tokens"]
    print(
        f"[DP 3 | Gear-2 Mediator] mediator_input_tokens={med_tok:,} (<6,500) | "
        f"hydrated_worker_tokens={wrk_tok:,} (<8,000) | targets={res['target_files']}"
    )
    assert med_tok < 6500, f"Expected mediator input < 6500 tokens, got {med_tok}"
    assert wrk_tok < 8000, f"Expected hydrated worker bundle < 8000 tokens, got {wrk_tok}"
    assert "GEAR-2 MEDIATOR CONTEXT PACK" in res["context_text"]
    assert "broutegpt_core/config.py" in res["context_text"]
    assert "broutegpt_core/cli.py" in res["context_text"]

    # 3. Verify graceful fallback to Gear 1 if deep mediator raises an error
    class FailingRouter:
        def query_autonomous(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
            raise RuntimeError("Simulated deep mediator timeout")

    fb_res = cc.compile_dp_context(dp=simple_dp, router=FailingRouter(), consecutive_failures=2)
    assert fb_res["gear"] == 2
    assert fb_res["mediator_ok"] is False
    assert fb_res["api_calls"] == 0
    assert fb_res["estimated_tokens"] < 8000
    print("[DP 3 | Graceful Fallback] mediator_error_fallback=PASS")

    print("\nDP 3 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

