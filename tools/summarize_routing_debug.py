#!/usr/bin/env python3
"""Summarize BrouteGPT routing diagnostics without printing prompts or credentials."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_events(path: Path) -> list[dict]:
    events: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                events.append(value)
        except json.JSONDecodeError as exc:
            print(f"[WARN] Skipping malformed JSONL line {line_no}: {exc}")
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", default="broutegpt_routing_debug.jsonl")
    args = parser.parse_args()
    path = Path(args.log).expanduser()
    if not path.is_file():
        print(f"Diagnostic log not found: {path}")
        return 2

    events = load_events(path)
    attempts = [e for e in events if e.get("event") == "api_attempt"]
    http_responses = [e for e in events if e.get("event") in ("provider_http_response", "provider_http_transport_error")]
    fallbacks = [e for e in events if e.get("event") == "fallback_decision"]
    validations = [e for e in events if e.get("event") == "output_validation_failure"]
    candidates = [e for e in events if e.get("event") == "candidate_filter"]
    retries = [e for e in events if e.get("event") == "native_tools_retry"]
    router_inits = [e for e in events if e.get("event") == "router_initialized"]

    print(f"Routing log: {path.resolve()}")
    print(f"Events: {len(events)} | Adapter attempts: {len(attempts)} | HTTP responses: {len(http_responses)} | candidate scans: {len(candidates)}")
    print()

    if router_inits:
        print("Router initialization / environment selection:")
        for e in router_inits:
            print(
                f"  mode={e.get('mode')} env_file={e.get('env_file')} "
                f"(exists={e.get('env_file_exists')}) cache_file={e.get('cache_file')} "
                f"(exists={e.get('cache_file_exists')})"
            )
            print(f"    configured keys: {e.get('configured_provider_keys')}")
            print(f"    cached models: {e.get('model_counts_by_provider')}")
            print(f"    option counts: {e.get('model_counts_by_option')}")
        print()

    if http_responses:
        print("Provider HTTP responses (works for chatbot and build modes):")
        for e in http_responses:
            status = e.get("http_status", "TRANSPORT_ERROR")
            print(
                f"  mode={e.get('mode')} | {e.get('provider')}:{e.get('model')} "
                f"| HTTP={status} | max_tokens={e.get('max_tokens')} "
                f"| prompt={e.get('prompt_chars')} chars system={e.get('system_prompt_chars')} chars "
                f"| history={e.get('history_message_count')} msgs/{e.get('history_chars')} chars "
                f"| tools={e.get('native_tool_count', 0)}"
            )
            if e.get("response_body"):
                print(f"    provider_error: {str(e['response_body'])[:1800]}")
            if e.get("error"):
                print(f"    transport_error: {str(e['error'])[:1200]}")
        print()

    if candidates:
        for event in candidates:
            print(f"[{event.get('stage')}] candidates={event.get('candidate_count')} active={event.get('active_count')}")
            for item in event.get("candidates", []):
                if not item.get("active"):
                    print(
                        f"  FILTERED {item.get('provider')}:{item.get('model')} "
                        f"model_cooldown={item.get('model_cooldown_remaining_sec')}s "
                        f"provider_cooldown={item.get('provider_cooldown_remaining_sec')}s"
                    )
        print()

    print("API attempts by stage/provider/model:")
    for e in attempts:
        status = e.get("status", "unknown")
        label = f"{e.get('stage')} | {e.get('provider')}:{e.get('model')} | {e.get('request_variant')}"
        detail = f"HTTP {e.get('http_status')}" if e.get("http_status") else e.get("error_type", "")
        print(f"  {status.upper():7} {label} | {detail}")
        if status == "error":
            if e.get("request_id"):
                print(f"           request_id={e['request_id']}")
            if e.get("endpoint"):
                print(f"           endpoint={e['endpoint']}")
            if e.get("response_body"):
                print(f"           response_body={str(e['response_body'])[:2000]}")
            elif e.get("error"):
                print(f"           error={str(e['error'])[:2000]}")
    print()

    if validations:
        print("Output-validator rejections (API call succeeded, output failed validation):")
        for e in validations:
            print(f"  {e.get('stage')} | {e.get('provider')}:{e.get('model')}")
            print(f"    reason: {e.get('validator_error')}")
            print(f"    preview: {str(e.get('output_preview') or '')[:900]!r}")
        print()

    if retries:
        print("Native-tool fallback retries:")
        for e in retries:
            print(f"  {e.get('provider')}:{e.get('model')} -> plain request retry")
            print(f"    cause: {str(e.get('reason') or '')[:1200]}")
        print()

    if fallbacks:
        print("Fallback decisions:")
        for e in fallbacks:
            print(
                f"  {e.get('stage')} | {e.get('provider')}:{e.get('model')} "
                f"| HTTP={e.get('http_status')} | action={e.get('cooldown_action')}"
            )
            print(f"    {str(e.get('error') or '')[:1600]}")
        print()

    status_counts = Counter(str(e.get("status")) for e in attempts)
    http_counts = Counter(str(e.get("http_status")) for e in attempts if e.get("http_status") is not None)
    http_status_counts = Counter(str(e.get("http_status")) for e in http_responses if e.get("http_status") is not None)
    print(f"Adapter attempt outcomes: {dict(status_counts)}")
    print(f"HTTP status counts: {dict(http_status_counts or http_counts)}")
    print(f"Validator failures: {len(validations)} | Native-tool retries: {len(retries)} | Fallback decisions: {len(fallbacks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
