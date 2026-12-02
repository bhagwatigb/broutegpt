#!/usr/bin/env python3
"""Compare provider HTTP attempts from a chatbot diagnostic log and a build log."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path


REQUEST_EVENTS = {"provider_http_request"}
RESPONSE_EVENTS = {"provider_http_response", "provider_http_transport_error"}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            if isinstance(row, dict):
                rows.append(row)
        except json.JSONDecodeError as exc:
            print(f"[WARN] {path}:{n}: invalid JSONL ({exc})")
    return rows


def collect_http_attempts(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    pending: dict[tuple[str, str, str], deque] = defaultdict(deque)
    for row in rows:
        if row.get("event") in REQUEST_EVENTS:
            key = (str(row.get("provider")), str(row.get("model")), str(row.get("endpoint")))
            pending[key].append(row)
    out = []
    for row in rows:
        if row.get("event") not in RESPONSE_EVENTS:
            continue
        key = (str(row.get("provider")), str(row.get("model")), str(row.get("endpoint")))
        req = pending[key].popleft() if pending[key] else {}
        out.append({**req, **row})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chatbot_log")
    parser.add_argument("build_log")
    args = parser.parse_args()
    chat_path = Path(args.chatbot_log).expanduser()
    build_path = Path(args.build_log).expanduser()
    for path in (chat_path, build_path):
        if not path.is_file():
            print(f"Log not found: {path}")
            return 2

    chat_rows = read_jsonl(chat_path)
    build_rows = read_jsonl(build_path)
    chat = collect_http_attempts(chat_path)
    build = collect_http_attempts(build_path)

    def print_router_init(label: str, rows: list[dict]) -> None:
        init_rows = [row for row in rows if row.get("event") == "router_initialized"]
        print(f"\n=== {label} router configuration ===")
        if not init_rows:
            print("No router initialization event found in this log.")
        for row in init_rows:
            print(f"  env file: {row.get('env_file')} (exists={row.get('env_file_exists')})")
            print(f"  cache:    {row.get('cache_file')} (exists={row.get('cache_file_exists')})")
            print(f"  keys:     {row.get('configured_provider_keys')}")
            print(f"  models:   {row.get('model_counts_by_provider')}")

    print_router_init("CHATBOT", chat_rows)
    print_router_init("BUILD", build_rows)

    def print_group(label: str, events: list[dict]) -> None:
        print(f"\n=== {label} ({len(events)} provider HTTP attempt(s)) ===")
        for e in events:
            status = e.get("http_status", "TRANSPORT_ERROR")
            print(
                f"{e.get('provider')}:{e.get('model')} | HTTP={status} "
                f"| max_tokens={e.get('max_tokens')} temp={e.get('temperature')} "
                f"| prompt={e.get('prompt_chars')} chars system={e.get('system_prompt_chars')} chars "
                f"| history={e.get('history_message_count')} msgs/{e.get('history_chars')} chars "
                f"| tools={e.get('native_tool_count', 0)} "
                f"| mode={e.get('mode')}"
            )
            if e.get("response_body"):
                print(f"  provider_error: {str(e['response_body'])[:1800]}")
            if e.get("error"):
                print(f"  transport_error: {str(e['error'])[:1200]}")

    print_group("CHATBOT", chat)
    print_group("BUILD", build)

    chat_by_model = defaultdict(list)
    build_by_model = defaultdict(list)
    for e in chat:
        chat_by_model[(e.get("provider"), e.get("model"))].append(e)
    for e in build:
        build_by_model[(e.get("provider"), e.get("model"))].append(e)

    common = sorted(set(chat_by_model) & set(build_by_model))
    print("\n=== Same provider/model comparison ===")
    if not common:
        print("No provider/model pair appeared in both logs. Compare the candidate sets and rerun with matching model selection.")
    for key in common:
        a = chat_by_model[key][-1]
        b = build_by_model[key][-1]
        fields = (
            "http_status", "max_tokens", "temperature", "prompt_chars",
            "system_prompt_chars", "history_message_count", "history_chars", "native_tool_count",
        )
        changes = [f"{field}: chatbot={a.get(field)!r} -> build={b.get(field)!r}" for field in fields if a.get(field) != b.get(field)]
        print(f"{key[0]}:{key[1]}")
        print("  " + ("; ".join(changes) if changes else "No differences in the recorded request metadata."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
