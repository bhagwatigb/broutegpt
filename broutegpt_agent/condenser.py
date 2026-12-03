import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from broutegpt_core.sources import _estimate_text_tokens
from .event_stream import AgentEvent, EventStream
from .router_adapter import CloudFirstRouter


MEMORY_MAX_LINES = 200
MEMORY_MAX_BYTES = 25 * 1024

SPEED_HISTORY_MAX_TOKENS = 5500
DEEP_HISTORY_MAX_TOKENS = 16000
DEFAULT_HISTORY_MAX_TOKENS = 12000


def _tier_history_cap(tier: str) -> int:
    norm = str(tier or "").strip().lower()
    if norm in ("speed", "fast_debug"):
        return SPEED_HISTORY_MAX_TOKENS
    if norm in ("deep", "max_context"):
        return DEEP_HISTORY_MAX_TOKENS
    return DEFAULT_HISTORY_MAX_TOKENS


def compute_dynamic_token_budget(
    model_input_limit: Optional[int],
    fallback_budget: int = 16000,
    reserve_tokens: int = 4096,
    tier: str = "smart",
) -> int:
    """
    Compute a safe history token budget from a model's input_limit while enforcing
    strict per-tier ceilings so 1M-context models never inflate turn prompts.
    """
    tier_cap = _tier_history_cap(tier)
    if model_input_limit is None:
        return min(fallback_budget, tier_cap)
    try:
        limit = int(model_input_limit)
    except (TypeError, ValueError):
        return min(fallback_budget, tier_cap)
    if limit <= 0:
        return min(fallback_budget, tier_cap)
    if limit <= 8192:
        return max(1024, min(int(limit * 0.65), limit - 1024, tier_cap))
    usable = int(limit * 0.70) - reserve_tokens
    return max(2048, min(usable, tier_cap))


def _clip_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 80:
        return text[:max_chars]
    half = max_chars // 2 - 20
    return f"{text[:half]}\n...[clipped {len(text) - max_chars} chars]...\n{text[-half:]}"


class RollingCondenser:
    """
    OpenHands-inspired model-agnostic context condenser:
      - Pinned Head: Always keeps the master 'goal' and latest 'plan' verbatim.
      - Active DP Anchor: Keeps current 'dp_start' blueprint + latest 'dp_verified' summary.
      - Condensed Middle: Summarizes older intermediate events into a cached factual
        memory block when token/event thresholds are exceeded.
      - Verbatim Tail: Preserves the most recent action/observation turns intact so
        any active model sees exact code diffs, tracebacks, and verification output.
    """

    def __init__(
        self,
        state_dir: str | Path,
        keep_tail_events: int = 24,
        condense_batch_min: int = 6,
        hook_engine: Optional[Any] = None,
    ) -> None:
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.state_dir / "condenser_state.json"
        self.memory_path = self.state_dir / "MEMORY.md"
        self.keep_tail_events = keep_tail_events
        self.condense_batch_min = condense_batch_min
        self.hook_engine = hook_engine
        self._summaries: Dict[str, Dict[str, Any]] = self._load_cache()

    def read_memory(self) -> str:
        """Return persisted cross-session Auto Memory from .broutegpt/MEMORY.md."""
        if not self.memory_path.exists():
            return ""
        try:
            return self.memory_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""

    def _enforce_memory_limits(self, text: str) -> str:
        lines = text.splitlines()
        if not lines:
            return ""
        if lines[0].startswith("# "):
            header = [lines[0]]
            body = lines[1:]
        else:
            header = []
            body = lines

        while len(header) + len(body) > MEMORY_MAX_LINES and body:
            body.pop(0)

        candidate = "\n".join(header + body) + "\n"
        while len(candidate.encode("utf-8")) > MEMORY_MAX_BYTES and body:
            body.pop(0)
            candidate = "\n".join(header + body) + "\n"

        raw = candidate.encode("utf-8")
        if len(raw) > MEMORY_MAX_BYTES:
            candidate = raw[:MEMORY_MAX_BYTES].decode("utf-8", errors="ignore").rstrip() + "\n"
        return candidate

    def append_memory(self, entry: str, category: str = "note") -> str:
        """Append a single-line durable note to .broutegpt/MEMORY.md and enforce 200-line / 25 KB caps."""
        clean = " | ".join(part.strip() for part in str(entry).splitlines() if part.strip())
        if not clean:
            return self.read_memory()
        existing = self.read_memory().strip()
        if not existing:
            existing = "# Auto Memory"
        updated = f"{existing}\n- [{category}] {clean}\n"
        bounded = self._enforce_memory_limits(updated)
        self.memory_path.write_text(bounded, encoding="utf-8")
        return bounded

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.write_text(json.dumps(self._summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def invalidate_after(self, max_event_id: int) -> None:
        """Drops any cached summary spanning events beyond `max_event_id` after rollback."""
        stale_keys = [
            key for key, entry in self._summaries.items()
            if int(entry.get("end_id", 0)) > max_event_id
        ]
        for k in stale_keys:
            self._summaries.pop(k, None)
        if stale_keys:
            self._save_cache()

    def rebase_dp_context(
        self,
        stream: EventStream,
        dp_index: int,
        recovery_brief: str,
        model: Optional[str] = None,
    ) -> AgentEvent:
        """
        Clean-slate context rebase for a stalled DP:
        Records a `context_rebase` boundary event containing the Proctor's
        `recovery_brief` so subsequent `compile_history()` calls exclude all
        poisoned events prior to this rebase while keeping `dp_start` and `MEMORY.md`.
        """
        dp_key = f"dp:{int(dp_index)}"
        if dp_key in self._summaries:
            self._summaries.pop(dp_key, None)
            self._save_cache()
        brief_clean = str(recovery_brief or "").strip() or "Resetting poisoned DP context; follow RECOVERY_BRIEF strictly."
        return stream.append(
            "context_rebase",
            f"[PROCTOR CLEAN-SLATE CONTEXT REBASE]\n{brief_clean}",
            dp_index=int(dp_index),
            model=model,
        )

    def _deterministic_digest(self, events: List[AgentEvent]) -> str:
        lines: List[str] = []
        for ev in events:
            model_tag = f" [{ev.model}]" if ev.model else ""
            snippet = _clip_text(ev.content.replace("\n", " "), 220)
            lines.append(f"- #{ev.id} (DP {ev.dp_index}, {ev.kind}{model_tag}): {snippet}")
        return "Condensed Execution History:\n" + "\n".join(lines)

    def _summarize_span(
        self,
        events: List[AgentEvent],
        router: Optional[CloudFirstRouter] = None,
        hook_engine: Optional[Any] = None,
    ) -> str:
        if not events:
            return ""
        start_id = events[0].id
        end_id = events[-1].id
        span_key = f"{start_id}:{end_id}"
        if span_key in self._summaries:
            return str(self._summaries[span_key]["summary"])

        active_hooks = hook_engine if hook_engine is not None else self.hook_engine
        hook_ctx = ""
        if active_hooks is not None:
            hook_res = active_hooks.dispatch(
                "PreCompact",
                {"start_id": start_id, "end_id": end_id, "event_count": len(events)},
            )
            if hook_res.blocked:
                blocked_digest = (
                    f"[PreCompact Hook Blocked LLM Condense: {hook_res.block_reason}]\n"
                    + self._deterministic_digest(events)
                )
                return blocked_digest
            if hook_res.additional_context:
                hook_ctx = hook_res.additional_context

        raw_transcript_lines: List[str] = []
        for ev in events:
            model_tag = f" via {ev.model}" if ev.model else ""
            raw_transcript_lines.append(
                f"[Event #{ev.id} | DP {ev.dp_index} | {ev.kind}{model_tag}]\n{_clip_text(ev.content, 1200)}"
            )
        transcript = "\n\n".join(raw_transcript_lines)

        summary_text = ""
        if router is not None:
            hook_note = f"\nAdditional Hook Context:\n{hook_ctx}\n" if hook_ctx else ""
            condense_prompt = (
                "Condense the following autonomous software-engineering event log into a compact, high-signal state summary "
                "so the next coding model can continue seamlessly without losing any technical facts.\n"
                "Include strictly:\n"
                "1. Files created/modified and their roles.\n"
                "2. Commands/tests executed and their outcomes.\n"
                "3. Bugs/errors hit and exact fixes applied.\n"
                "4. Any unresolved blockers or constraints.\n"
                f"{hook_note}\n"
                f"EVENTS #{start_id} TO #{end_id}:\n{transcript}"
            )
            try:
                summary_text, _ = router.query_autonomous(
                    prompt=condense_prompt,
                    system_prompt="You are a concise technical state condenser. Output factual bullet points only.",
                    tier="speed",
                    temperature=0.0,
                    max_tokens=900,
                )
            except Exception:
                summary_text = ""

        if not summary_text.strip():
            summary_text = self._deterministic_digest(events)

        if hook_ctx:
            summary_text = f"[PreCompact additionalContext]\n{hook_ctx}\n\n{summary_text.strip()}"

        self._summaries[span_key] = {
            "start_id": start_id,
            "end_id": end_id,
            "event_count": len(events),
            "summary": summary_text.strip(),
        }
        self._save_cache()
        return summary_text.strip()


    def _format_event_turn(self, ev: AgentEvent, max_chars: int = 3500) -> Dict[str, str]:
        role = "assistant" if ev.kind == "action" else "user"
        header = f"[Event #{ev.id} | DP {ev.dp_index} | {ev.kind.upper()}" + (f" | {ev.model}]" if ev.model else "]")
        body = _clip_text(ev.content, max_chars)
        return {"role": role, "content": f"{header}\n{body}"}

    def compile_history(
        self,
        stream: EventStream,
        target_token_budget: Optional[int] = 16000,
        active_dp_index: Optional[int] = None,
        router: Optional[CloudFirstRouter] = None,
        model_input_limit: Optional[int] = None,
        tier: str = "smart",
    ) -> Dict[str, Any]:
        """
        Builds a strictly bounded, per-DP-isolated `history` list (alternating
        user/assistant messages) from `stream` + `.broutegpt/MEMORY.md` so prior
        DP logs never leak into the active DP turn budget.
        """
        resolved_limit = model_input_limit
        if resolved_limit is None and router is not None and hasattr(router, "get_active_input_limit"):
            try:
                resolved_limit = router.get_active_input_limit(tier=tier)
            except Exception:
                resolved_limit = None

        tier_cap = _tier_history_cap(tier)
        fallback = min(int(target_token_budget) if target_token_budget is not None else tier_cap, tier_cap)
        effective_budget = (
            compute_dynamic_token_budget(resolved_limit, fallback_budget=fallback, tier=tier)
            if resolved_limit is not None
            else fallback
        )

        events = stream.events
        if not events:
            return {
                "history": [],
                "estimated_tokens": 0,
                "condensed_count": 0,
                "kept_verbatim_count": 0,
                "target_token_budget": effective_budget,
            }

        pinned_ids: set[int] = set()
        head_events: List[AgentEvent] = []

        if active_dp_index is not None:
            # Strict per-DP history boundary: anchor ONLY active dp_start + bounded MEMORY.md
            dp_start_ev = stream.latest_by_kind("dp_start", dp_index=active_dp_index)
            if dp_start_ev is not None:
                pinned_ids.add(dp_start_ev.id)
                head_events.append(dp_start_ev)

            # If the Deep Proctor issued a clean-slate context rebase for this DP,
            # drop all poisoned action/observation events prior to that rebase boundary.
            rebase_ev = stream.latest_by_kind("context_rebase", dp_index=active_dp_index)
            min_scoped_id = int(rebase_ev.id) if rebase_ev is not None else 0

            # Isolate non-pinned events strictly to the active DP (and post-rebase if rebased)
            scoped_events = [
                e for e in events
                if int(getattr(e, "dp_index", 0) or 0) == int(active_dp_index)
                and e.id not in pinned_ids
                and e.id >= min_scoped_id
                and e.kind not in ("plan", "rules", "goal")
            ]
        else:
            goal_ev = next((e for e in events if e.kind == "goal"), None)
            if goal_ev is not None:
                pinned_ids.add(goal_ev.id)
                head_events.append(goal_ev)
            scoped_events = [
                e for e in events
                if e.id not in pinned_ids and e.kind not in ("plan", "rules")
            ]

        is_speed = str(tier or "").strip().lower() in ("speed", "fast_debug")
        max_tail = 8 if is_speed else min(self.keep_tail_events, 14)
        tail_slice = scoped_events[-max_tail:] if max_tail > 0 else []
        middle_slice = scoped_events[: max(0, len(scoped_events) - len(tail_slice))]

        mem_digest = ""
        raw_mem = self.read_memory().strip()
        if raw_mem:
            mem_lines = [ln for ln in raw_mem.splitlines() if ln.strip()][-12:]
            mem_digest = _clip_text("\n".join(mem_lines), 1200 if is_speed else 2400)

        head_cap = 1800 if is_speed else 3200
        recent_cap = 2600 if is_speed else 6000
        base_item_cap = 1400 if is_speed else 2600

        def _assemble(
            head_list: List[AgentEvent],
            middle_summary: str,
            tail_list: List[AgentEvent],
            per_item_chars: int,
        ) -> List[Dict[str, str]]:
            raw_msgs: List[Dict[str, str]] = []
            if mem_digest:
                raw_msgs.append({
                    "role": "user",
                    "content": f"[VERIFIED MILESTONES (.broutegpt/MEMORY.md)]\n{mem_digest}",
                })
            for h in head_list:
                raw_msgs.append(self._format_event_turn(h, max_chars=min(head_cap, max(per_item_chars, 1200))))
            if middle_summary:
                raw_msgs.append({
                    "role": "user",
                    "content": f"[CONDENSED ACTIVE DP HISTORY]\n{_clip_text(middle_summary, per_item_chars * 2)}",
                })
            recent_cutoff = max(0, len(tail_list) - 3)
            for idx_t, t in enumerate(tail_list):
                item_cap = min(recent_cap, max(per_item_chars, 1800)) if idx_t >= recent_cutoff else per_item_chars
                raw_msgs.append(self._format_event_turn(t, max_chars=item_cap))

            coalesced: List[Dict[str, str]] = []
            for msg in raw_msgs:
                if coalesced and coalesced[-1]["role"] == msg["role"]:
                    coalesced[-1]["content"] += "\n\n" + msg["content"]
                else:
                    coalesced.append(dict(msg))
            return coalesced

        raw_candidate = _assemble(head_events, "", middle_slice + tail_slice, per_item_chars=base_item_cap)
        raw_tokens = sum(_estimate_text_tokens(m["content"]) for m in raw_candidate)

        condensed_summary = ""
        condensed_count = 0
        active_tail = list(tail_slice)

        if middle_slice and (len(middle_slice) >= self.condense_batch_min or raw_tokens > effective_budget):
            condensed_summary = self._deterministic_digest(middle_slice)
            condensed_count = len(middle_slice)
        else:
            active_tail = middle_slice + tail_slice

        per_item_chars = base_item_cap
        compiled = _assemble(head_events, condensed_summary, active_tail, per_item_chars=per_item_chars)
        est_tokens = sum(_estimate_text_tokens(m["content"]) for m in compiled)

        while est_tokens > effective_budget and (len(active_tail) > 2 or per_item_chars > 250):
            if len(active_tail) > 2:
                dropped = active_tail.pop(0)
                middle_slice.append(dropped)
                condensed_summary = self._deterministic_digest(middle_slice)
                condensed_count = len(middle_slice)
            else:
                per_item_chars = max(250, int(per_item_chars * 0.65))
            compiled = _assemble(head_events, condensed_summary, active_tail, per_item_chars=per_item_chars)
            est_tokens = sum(_estimate_text_tokens(m["content"]) for m in compiled)

        return {
            "history": compiled,
            "estimated_tokens": est_tokens,
            "condensed_count": condensed_count,
            "kept_verbatim_count": len(head_events) + len(active_tail),
            "target_token_budget": effective_budget,
        }

