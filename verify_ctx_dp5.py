import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.router_adapter import CloudFirstRouter  # noqa: E402
from broutegpt_agent.task_model_scorer import TaskModelScorer  # noqa: E402
from broutegpt_core.router import FreeLLMRouter, ProviderAPIError  # noqa: E402


TEST_CACHE: Dict[str, Any] = {
    "models_by_option": {
        "1": [
            {"id": "qwen2.5-coder:7b", "provider": "ollama", "input_limit": 8192, "output_limit": 4096, "vision": False, "chat": True, "est_tps": 35.0},
        ],
        "2": [
            {"id": "gemini-2.5-flash", "provider": "gemini", "input_limit": 1048576, "output_limit": 65536, "vision": True, "chat": True, "est_tps": 175.0},
        ],
        "3": [
            {"id": "llama-3.1-8b-instant", "provider": "groq", "input_limit": 131072, "output_limit": 8192, "vision": False, "chat": True, "est_tps": 350.0},
            {"id": "tiny-8k-groq", "provider": "groq", "input_limit": 8192, "output_limit": 2048, "vision": False, "chat": True, "est_tps": 420.0},
        ],
        "5": [
            {"id": "hf-model-1", "provider": "huggingface", "input_limit": 32768, "output_limit": 4096, "vision": False, "chat": True, "est_tps": 220.0},
            {"id": "hf-model-2", "provider": "huggingface", "input_limit": 32768, "output_limit": 4096, "vision": False, "chat": True, "est_tps": 210.0},
        ],
    },
    "role_config": {
        "deep_synthesis": [
            {"provider": "gemini", "id": "gemini-2.5-flash"},
        ],
    },
}


def _http_err(provider: str, model_id: str, status: int, body: str) -> ProviderAPIError:
    resp = requests.Response()
    resp.status_code = status
    resp.reason = "Error"
    resp._content = body.encode("utf-8")
    return ProviderAPIError(provider, model_id, f"https://api.example.test/{provider}", resp)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        env_file = tmp_dir / ".env"
        env_file.write_text(
            "GEMINI_API_KEY=AIzaSyDummyKey1234567890\n"
            "GROQ_API_KEY=gsk_DummyKey1234567890123456\n"
            "HF_API_KEY=hf_DummyKey1234567890123456\n",
            encoding="utf-8",
        )
        cache_file = tmp_dir / ".free_models_cache.json"
        cache_file.write_text(json.dumps(TEST_CACHE, indent=2), encoding="utf-8")

        base_router = FreeLLMRouter(
            env_path=str(env_file),
            cache_path=str(cache_file),
            force_refresh=False,
            local_models_enabled=False,
        )
        base_router.configure_non_interactive("7")

        catalog = {
            "speed": [
                ("gemini", "gemini-2.5-flash"),
                ("groq", "llama-3.1-8b-instant"),
                ("groq", "tiny-8k-groq"),
                ("huggingface", "hf-model-1"),
                ("huggingface", "hf-model-2"),
            ],
            "deep": [
                ("gemini", "gemini-2.5-flash"),
            ],
        }
        scorer = TaskModelScorer(tmp_dir, reset=True, models_by_tier=catalog)
        cr = CloudFirstRouter(router=base_router, task_scorer=scorer)

        # 1. Context-fit tie-breaking: a 10,000-token prompt must demote tiny-8k-groq (8192 * 0.85 = 6963 < 10000)
        # while keeping ALL 5 cloud models in get_cloud_candidates()
        big_prompt = "x " * 20000  # ~10,000 tokens
        cands_big, _ = cr.get_cloud_candidates(prompt=big_prompt, tier="speed")
        assert len(cands_big) == 5, f"Expected all 5 cloud models preserved, got {len(cands_big)}"
        ids_big = [f"{m['provider']}:{m['id']}" for m in cands_big]
        assert ids_big.index("groq:llama-3.1-8b-instant") < ids_big.index("groq:tiny-8k-groq"), (
            f"Expected llama-3.1-8b-instant ahead of tiny-8k-groq for 10k prompt, got {ids_big}"
        )
        print(f"[DP 5 | Context-Fit Tie-Break] preserved_models={len(cands_big)}/5 | order={ids_big}")

        # 2. Session 402 failure demotes huggingface models behind healthy models while keeping score == 0
        def fail_hf_402(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            if prov == "huggingface":
                raise _http_err(prov, mid, 402, '{"error":"Monthly credits exceeded"}')
            if prov == "groq" and mid == "tiny-8k-groq":
                raise _http_err(prov, mid, 400, '{"error":"Bad request"}')
            return '{"thought":"ok","action":"list_dir","path":"."}'

        with patch.object(base_router, "_call_model", side_effect=fail_hf_402):
            _, winner = cr.query_autonomous(prompt="short prompt", tier="speed", max_tokens=64)

        assert winner in ("groq:llama-3.1-8b-instant", "gemini:gemini-2.5-flash"), f"Unexpected winner: {winner}"
        # Verify TaskModelScorer floor invariant (never negative!)
        assert scorer.get_score("speed", "huggingface", "hf-model-1") == 0
        assert scorer.get_score("speed", "groq", "tiny-8k-groq") == 0

        # Clear cooldowns to verify session-health tie-breaker still ranks untried hf-model-2 AFTER gemini/llama
        base_router._cooldown_until.clear()
        cands_after, _ = cr.get_cloud_candidates(prompt="short prompt", tier="speed")
        ids_after = [f"{m['provider']}:{m['id']}" for m in cands_after]
        assert len(ids_after) == 5, "Zero models may be dropped from get_cloud_candidates"
        assert ids_after.index("gemini:gemini-2.5-flash") < ids_after.index("huggingface:hf-model-2")
        assert ids_after.index("groq:llama-3.1-8b-instant") < ids_after.index("huggingface:hf-model-1")
        print(f"[DP 5 | Session-Health Tie-Break & 0-Floor] score_floor=0 | post_402_order={ids_after}")

    print("\nDP 5 VERIFICATION PASSED!")


if __name__ == "__main__":
    main()

