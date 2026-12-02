import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broutegpt_agent.dp_orchestrator import STEP_SYSTEM_PROMPT, _validate_step_action  # noqa: E402
from broutegpt_agent.router_adapter import CloudFirstRouter  # noqa: E402
from broutegpt_core.router import FreeLLMRouter  # noqa: E402


def _inspect_existing_stream(project_dir: Path, tail_events: int = 25) -> None:
    events_file = project_dir / ".broutegpt" / "events.jsonl"
    print(f"\n=== 1. EXISTING WORKSPACE STREAM ({events_file}) ===")
    if not events_file.is_file():
        print("  (No events.jsonl found in target project_dir)")
        return

    lines = events_file.read_text(encoding="utf-8", errors="replace").splitlines()
    recent = lines[-tail_events:]
    print(f"  Total events: {len(lines)} | Showing last {len(recent)}:")
    for raw in recent:
        try:
            ev = json.loads(raw)
        except Exception:
            continue
        kind = ev.get("kind", "?")
        dp_idx = ev.get("dp_index", "?")
        model = ev.get("model") or ""
        content = str(ev.get("content") or "").strip().replace("\n", " ")
        if len(content) > 160:
            content = content[:160] + "..."
        print(f"  [DP {dp_idx} | {kind:<11} | {model:<34}] {content}")


def _run_live_speed_probe(repo_root: Path, max_candidates: int = 12) -> None:
    print("\n=== 2. LIVE SPEED-TIER SILENCED FAILURE & OUTPUT PROBE ===")
    env_path = repo_root / ".env"
    cache_path = repo_root / ".free_models_cache.json"
    print(f"  Env   : {env_path} (exists={env_path.is_file()})")
    print(f"  Cache : {cache_path} (exists={cache_path.is_file()})")

    with tempfile.TemporaryDirectory() as tmp:
        debug_log = Path(tmp) / "speed_silenced_diag.jsonl"
        os.environ["BROUTEGPT_ROUTING_DEBUG"] = "1"
        os.environ["BROUTEGPT_ROUTING_LOG"] = str(debug_log)

        base = FreeLLMRouter(
            env_path=str(env_path),
            cache_path=str(cache_path),
            force_refresh=False,
            local_models_enabled=False,
        )
        base.configure_non_interactive("7")
        cr = CloudFirstRouter(router=base)

        candidates, _ = cr.get_cloud_candidates(
            prompt="Inspect workspace and list directory.",
            tier="speed",
            system_prompt=STEP_SYSTEM_PROMPT,
        )
        print(f"  Active speed candidates: {len(candidates)} (probing top {min(max_candidates, len(candidates))})\n")

        probe_prompt = (
            "ACTIVE DECISION POINT: DP 125 — Test speed step (Step 2/16, Escalation Tier: speed)\n"
            "GOAL: Verify speed-tier step output.\n\n"
            "Choose your next single JSON action (`list_dir` on `.`) and include a concise `thought` field."
        )

        # Run a single query_autonomous call with native_tools=True and _validate_step_action
        # so every silenced fallback error, HTTP status, validator error, and raw output is captured.
        t0 = time.perf_counter()
        try:
            reply, winner = cr.query_autonomous(
                prompt=probe_prompt,
                system_prompt=STEP_SYSTEM_PROMPT,
                tier="speed",
                temperature=0.15,
                validator=_validate_step_action,
                use_native_tools=True,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            print(f"\n  FINAL WINNER : {winner} ({elapsed}s)")
            print(f"  RAW REPLY    : {reply!r}")
            try:
                parsed = json.loads(reply)
                has_thought = bool(str(parsed.get("thought") or "").strip())
                print(f"  PARSED JSON  : action={parsed.get('action')} | has_thought={has_thought}")
            except Exception as parse_exc:
                print(f"  JSON PARSE   : FAILED ({parse_exc})")
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            print(f"\n  ALL SPEED CANDIDATES FAILED ({elapsed}s): {exc}")

        print("\n=== 3. SILENCED FALLBACK REASONS (from CloudFirstRouter.call_log) ===")
        for idx, entry in enumerate(cr.call_log, 1):
            status = entry.get("status")
            model = entry.get("model")
            lat = entry.get("latency_sec")
            if status == "ok":
                print(f"  #{idx:02d} [OK   ] {model} ({lat}s) | tokens={entry.get('prompt_tokens')}+{entry.get('completion_tokens')}")
            else:
                http_code = entry.get("http_status")
                err = str(entry.get("error") or "").replace("\n", " ")[:220]
                print(f"  #{idx:02d} [FAIL ] {model} ({lat}s) | http={http_code} | reason={err}")

        if debug_log.is_file():
            print("\n=== 4. FULL SILENCED EVENTS (BROUTEGPT_ROUTING_DEBUG) ===")
            for raw in debug_log.read_text(encoding="utf-8").splitlines():
                ev = json.loads(raw)
                etype = ev.get("event")
                if etype in ("api_attempt", "native_tools_retry", "output_validation_failure", "fallback_decision"):
                    if etype == "api_attempt" and ev.get("status") == "ok":
                        continue
                    print(
                        f"  [{etype}] {ev.get('provider')}:{ev.get('model')} | "
                        f"variant={ev.get('request_variant', '')} | "
                        f"http={ev.get('http_status', '')} | "
                        f"reason={str(ev.get('error') or ev.get('validator_error') or ev.get('reason') or '')[:220]}"
                    )


def main() -> int:
    playground_dir = Path.home() / "broutegpt_playground"
    if playground_dir.is_dir():
        _inspect_existing_stream(playground_dir, tail_events=25)
    _run_live_speed_probe(ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

