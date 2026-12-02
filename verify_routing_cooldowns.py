import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.router_adapter import CloudFirstRouter  # noqa: E402
from broutegpt_core.router import FreeLLMRouter, ProviderAPIError  # noqa: E402


SAMPLE_CACHE: Dict[str, Any] = {
    "models_by_option": {
        "1": [
            {"id": "qwen2.5-coder:7b", "provider": "ollama", "input_limit": 8192, "output_limit": 4096, "vision": False, "chat": True, "est_tps": 35.0},
        ],
        "2": [
            {"id": "gemini-2.5-flash", "provider": "gemini", "input_limit": 1048576, "output_limit": 65536, "vision": True, "chat": True, "est_tps": 175.0},
        ],
        "4": [
            {"id": "particle-ai/particle-1:free", "provider": "openrouter", "input_limit": 1048576, "output_limit": 943718, "vision": True, "chat": True, "est_tps": 55.0},
        ],
    },
    "role_config": {
        "deep_synthesis": [
            {"provider": "openrouter", "id": "particle-ai/particle-1:free"},
            {"provider": "gemini", "id": "gemini-2.5-flash"},
        ],
    },
}


def _fake_http_error(provider: str, model_id: str, status_code: int, body: str) -> ProviderAPIError:
    resp = requests.Response()
    resp.status_code = status_code
    resp.reason = "Error"
    resp._content = body.encode("utf-8")
    return ProviderAPIError(provider, model_id, f"https://api.example.test/{provider}", resp)


def _make_seeded_router(tmp_dir: Path, local_models_enabled: bool = False) -> FreeLLMRouter:
    env_file = tmp_dir / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=AIzaSyDummyDiagnosticKey123456\n"
        "OPENROUTER_API_KEY=sk-or-v1-dummy-diagnostic-key-123456\n",
        encoding="utf-8",
    )
    cache_file = tmp_dir / ".free_models_cache.json"
    cache_file.write_text(json.dumps(SAMPLE_CACHE, indent=2), encoding="utf-8")
    router = FreeLLMRouter(
        env_path=str(env_file),
        cache_path=str(cache_file),
        force_refresh=False,
        local_models_enabled=local_models_enabled,
    )
    router.configure_non_interactive("7")
    return router


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Verify no model/provider retirement & cooldown <= 20s
        r1 = _make_seeded_router(tmp_dir, local_models_enabled=False)
        cr1 = CloudFirstRouter(router=r1)
        assert not hasattr(cr1, "_provider_cooldown_until"), "Provider cooldown/retire map should be removed"

        def fail_404_openrouter(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            if prov == "openrouter":
                raise _fake_http_error(prov, mid, 404, '{"error":"No endpoints"}')
            return '{"thought":"ok","action":"list_dir","path":"."}'

        t_before = time.time()
        with patch.object(r1, "_call_model", side_effect=fail_404_openrouter):
            _, used = cr1.query_autonomous(prompt="ping", tier="default", max_tokens=64)
        cd_rem = r1._cooldown_until.get(("openrouter", "particle-ai/particle-1:free"), 0.0) - t_before
        cached_or = r1.models_by_option.get("4", [])
        print(f"[1. No Retiring & <=20s Cooldown] winner={used} | cooldown_sec={cd_rem:.1f}s | cached_or_kept={len(cached_or) == 1}")
        assert 0.0 < cd_rem <= 20.5, f"Expected cooldown <= 20s, got {cd_rem}"
        assert len(cached_or) == 1, "404 model must NOT be deleted/retired from cache"

        # 2. Verify local models disabled by default & toggleable
        assert cr1.get_ollama_candidates() == [], "Local Ollama must be disabled by default"
        r1.set_local_models_enabled(True)
        assert len(cr1.get_ollama_candidates()) == 1, "Local Ollama should activate when toggled ON"
        r1.set_local_models_enabled(False)
        print("[2. Local Models Switch] disabled_by_default=PASS | toggle_on_off=PASS")

        # 3. Verify Reconfiguration Drive (r) runs on cloud exhaustion and resumes cloud routing
        r3 = _make_seeded_router(tmp_dir, local_models_enabled=False)
        cr3 = CloudFirstRouter(router=r3)
        reconfig_called = {"count": 0}
        attempts: List[str] = []

        def fake_discover() -> None:
            reconfig_called["count"] += 1
            r3.models_by_option["2"] = [
                {"id": "gemini-3.5-flash", "provider": "gemini", "input_limit": 1048576, "output_limit": 65536, "vision": True, "chat": True, "est_tps": 175.0}
            ]
            r3.role_config["deep_synthesis"] = [{"provider": "gemini", "id": "gemini-3.5-flash"}]

        def exhaust_then_recover(prov: str, mid: str, *a: Any, **kw: Any) -> str:
            attempts.append(f"{prov}:{mid}")
            if mid == "gemini-3.5-flash":
                return '{"thought":"recovered","action":"list_dir","path":"."}'
            raise _fake_http_error(prov, mid, 429, '{"error":"Rate limit"}')

        with patch.object(r3, "discover_and_cache_models", side_effect=fake_discover), patch.object(r3, "_call_model", side_effect=exhaust_then_recover):
            _, winner3 = cr3.query_autonomous(prompt="ping", tier="deep", max_tokens=64)

        print(f"[3. Cloud Exhaustion -> Reconfig Drive (r) -> Resume] reconfig_runs={reconfig_called['count']} | winner={winner3} | attempts={attempts}")
        assert reconfig_called["count"] == 1 and winner3 == "gemini:gemini-3.5-flash"
        print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()

