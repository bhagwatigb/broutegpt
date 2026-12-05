import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

from broutegpt import (
    FreeLLMRouter,
    _deep_reasoning_score,
    _estimate_model_tps,
    _estimate_text_tokens,
    _is_deep_reasoning_model,
    _sort_models,
    _sort_models_by_speed,
)

NON_CODING_MODEL_KEYWORDS = (
    "image",
    "imagen",
    "lyria",
    "nano-banana",
    "transcribe",
    "whisper",
    "tts",
    "audio",
    "nvclip",
    "video-detector",
    "content-safety",
    "gliner",
    "guard",
    "moderation",
    "embed",
    "rerank",
)


def _clear_status_line(is_tty: bool) -> None:
    if is_tty:
        sys.stdout.write("\r\033[2K")
        sys.stdout.flush()


def _write_status_line(msg: str, is_tty: bool) -> None:
    if is_tty:
        cols = shutil.get_terminal_size((100, 24)).columns
        clipped = msg[: max(24, cols - 1)]
        sys.stdout.write(f"\r\033[2K{clipped}")
        sys.stdout.flush()


def _compose_build_tool_system_prompt(
    base_prompt: Optional[str],
    *,
    native_tools_enabled: bool,
    provider: str,
    model_id: str,
) -> Optional[str]:
    """Give build models one unambiguous output contract per API request."""
    if base_prompt is None:
        base = ""
    else:
        base = base_prompt.rstrip()

    if native_tools_enabled:
        mode = (
            "\n\nNATIVE FUNCTION-CALL MODE (THIS REQUEST INCLUDES FUNCTION TOOLS):\n"
            "Invoke the exact function name(s) supplied in this request's tools list. "
            "Use only those registered names and match their declared argument schemas. "
            "Do not return a JSON action envelope as assistant text in this mode. "
            "Do not invent a function named commentary, analysis, final, or any other name "
            "that is not in the supplied tools list."
        )
        if "gpt-oss" in model_id.lower():
            mode += (
                "\n\nGPT-OSS / HARMONY TOOL-CALL CONVENTION:\n"
                "Valid message channels are analysis, commentary, and final. "
                "When invoking a supplied function, use commentary as the MESSAGE CHANNEL "
                "and set the recipient to the exact supplied function name. "
                "The word commentary is a channel label, NEVER a function/tool name or recipient."
            )
    else:
        mode = (
            "\n\nJSON ACTION MODE (THIS REQUEST HAS NO NATIVE FUNCTION TOOLS):\n"
            "Do not attempt a function/tool call. Return only a valid JSON action object or "
            "a JSON action batch using the action schemas in this system prompt. "
            "Include a concise thought field."
        )

    return f"{base}{mode}" if base else mode.lstrip()


MODEL_API_FEEDBACK_COLUMNS = [
    "timestamp",
    "run_mode",
    "dp_id",
    "step",
    "tier",
    "stage",
    "attempt_index",
    "provider",
    "model_id",
    "model",
    "outcome",
    "http_status",
    "error_category",
    "input_tokens",
    "output_tokens",
    "attempt_duration_sec",
    "cumulative_reroute_time_sec",
    "reroutes_before_event",
    "reroute_reason",
]


def _sanitize_feedback_reason(text: str, max_len: int = 400) -> str:
    cleaned = re.sub(
        r"([?&](?:key|api_key|apikey|token)=)[^&\s'\"]+",
        r"\1REDACTED",
        str(text or ""),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1REDACTED", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(?:AIza[0-9A-Za-z_\-]{16,}|gsk_[0-9A-Za-z_\-]{16,}|sk-or-v1-[0-9A-Za-z_\-]{16,}|nvapi-[0-9A-Za-z_\-]{16,}|hf_[0-9A-Za-z_\-]{16,})\b",
        "REDACTED_KEY",
        cleaned,
    )
    single_line = " ".join(cleaned.split())
    return single_line[:max_len]


def _classify_feedback_error(exc: BaseException) -> tuple[str, str]:
    raw_status = getattr(exc, "status_code", None)
    msg = str(exc or "")
    low = msg.lower()

    status_str = ""
    if raw_status is not None:
        status_str = str(int(raw_status))
    else:
        m = re.search(
            r"(?:http(?:\s+error)?|status(?:_code)?|error)\s*[:=]?\s*(400|401|403|404|408|413|422|429|500|502|503|504)\b",
            low,
        )
        if not m:
            m = re.search(
                r"\b(429|504|503|502|500|413|404|403|401)\b(?=\s*(?:too many|gateway|service|bad gateway|internal|payload|not found|forbidden|unauthorized|error))",
                low,
            )
        if m:
            status_str = m.group(1)

    if "validator rejected output" in low:
        return status_str, "validator_rejected"
    if "repetition loop" in low:
        return status_str, "repetition_loop"
    if any(k in low for k in ("context length", "maximum context", "too many tokens", "token limit", "context_length_exceeded")) or status_str == "413":
        return status_str or "413", "context_overflow"
    if status_str == "429" or "rate limit" in low or "quota" in low:
        return status_str or "429", "rate_limit_429"
    if status_str == "504" or "gateway timeout" in low:
        return status_str or "504", "gateway_timeout_504"
    if status_str == "404" or "not found" in low or "no endpoints" in low:
        return status_str or "404", "not_found_404"
    if status_str == "403" or "forbidden" in low:
        return status_str or "403", "forbidden_403"
    if status_str == "401" or "unauthorized" in low or "invalid api key" in low:
        return status_str or "401", "unauthorized_401"
    if status_str in ("400", "422"):
        return status_str, "bad_request_" + status_str
    if status_str in ("500", "502", "503"):
        return status_str, "server_error_" + status_str
    if isinstance(exc, TimeoutError) or "timed out" in low or "timeout" in low:
        return status_str, "timeout"
    if "cooldown active" in low:
        return status_str, "cooldown_active"
    return status_str, type(exc).__name__


class CloudFirstRouter:
    """
    Wraps FreeLLMRouter so all eligible cloud models (Gemini, Groq, OpenRouter,
    NVIDIA NIM, Hugging Face) are tried first across tiered strategies, and
    local Ollama is used STRICTLY as a last-resort fallback when every eligible
    cloud model has failed or entered cooldown.

    Transient routing/fallback attempts overwrite a single terminal line and
    auto-erase once a model succeeds so console output stays clean.
    """

    def __init__(
        self,
        router: Optional[FreeLLMRouter] = None,
        hook_engine: Optional[Any] = None,
        local_models_enabled: Optional[bool] = None,
        task_scorer: Optional[Any] = None,
        feedback_csv_path: Optional[str | Path] = None,
        **router_kwargs: Any,
    ) -> None:
        if router is None and local_models_enabled is not None:
            router_kwargs["local_models_enabled"] = bool(local_models_enabled)
        self.router = router if router is not None else FreeLLMRouter(**router_kwargs)
        if local_models_enabled is not None and hasattr(self.router, "set_local_models_enabled"):
            self.router.set_local_models_enabled(bool(local_models_enabled))
        self.hook_engine = hook_engine
        self.task_scorer = task_scorer
        self.feedback_csv_path: Optional[Path] = (
            Path(feedback_csv_path).expanduser().resolve() if feedback_csv_path is not None else None
        )
        self._feedback_lock = threading.Lock()
        self._feedback_context: Dict[str, Any] = {"dp_id": 0, "step": 0, "run_mode": "direct"}
        self.last_winning_tier: Optional[str] = None
        self.last_winning_model: Optional[str] = None
        self.call_log: List[Dict[str, Any]] = []
        self._session_model_penalties: Dict[tuple[str, str], int] = {}
        self._session_provider_penalties: Dict[str, int] = {}

    def set_task_scorer(self, task_scorer: Optional[Any]) -> None:
        """Attach or replace the task-isolated empirical model scorer."""
        self.task_scorer = task_scorer

    def set_feedback_csv_path(self, csv_path: Optional[str | Path]) -> None:
        """Set the persistent per-project model_api_feedback.csv path (never deleted across runs)."""
        self.feedback_csv_path = Path(csv_path).expanduser().resolve() if csv_path is not None else None

    def set_feedback_context(
        self,
        *,
        dp_id: Optional[int] = None,
        step: Optional[int] = None,
        run_mode: Optional[str] = None,
    ) -> None:
        """Update active DP/step/run_mode metadata attached to subsequent API feedback rows."""
        if dp_id is not None:
            self._feedback_context["dp_id"] = int(dp_id)
        if step is not None:
            self._feedback_context["step"] = int(step)
        if run_mode is not None:
            self._feedback_context["run_mode"] = str(run_mode)

    def _append_model_api_feedback(
        self,
        *,
        tier: str,
        stage: str,
        attempt_index: int,
        provider: str,
        model_id: str,
        outcome: str,
        http_status: str,
        error_category: str,
        input_tokens: int,
        output_tokens: int,
        attempt_duration_sec: float,
        cumulative_reroute_time_sec: float,
        reroutes_before_event: int,
        reroute_reason: str,
    ) -> None:
        """Append one telemetry/reroute row to `<project_dir>/.broutegpt/model_api_feedback.csv`."""
        if self.feedback_csv_path is None:
            return
        try:
            with self._feedback_lock:
                self.feedback_csv_path.parent.mkdir(parents=True, exist_ok=True)
                write_header = (not self.feedback_csv_path.exists()) or self.feedback_csv_path.stat().st_size == 0
                row = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_mode": self._feedback_context.get("run_mode", "direct"),
                    "dp_id": self._feedback_context.get("dp_id", 0),
                    "step": self._feedback_context.get("step", 0),
                    "tier": tier,
                    "stage": stage,
                    "attempt_index": attempt_index,
                    "provider": provider,
                    "model_id": model_id,
                    "model": f"{provider}:{model_id}",
                    "outcome": outcome,
                    "http_status": http_status,
                    "error_category": error_category,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                    "attempt_duration_sec": round(float(attempt_duration_sec), 3),
                    "cumulative_reroute_time_sec": round(float(cumulative_reroute_time_sec), 3),
                    "reroutes_before_event": int(reroutes_before_event),
                    "reroute_reason": _sanitize_feedback_reason(reroute_reason),
                }
                with self.feedback_csv_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=MODEL_API_FEEDBACK_COLUMNS)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(row)
        except Exception as exc:
            print(f"[ModelAPIFeedback] Could not append to {self.feedback_csv_path}: {exc}", file=sys.stderr)

    @staticmethod
    def _normalize_scorer_tier(tier: str) -> Optional[str]:
        norm = str(tier or "").strip().lower()
        if norm in ("deep", "max_context"):
            return "deep"
        if norm in ("speed", "fast_debug"):
            return "speed"
        return None

    def _record_session_health(
        self,
        provider: str,
        model_id: str,
        *,
        succeeded: bool,
        http_status: str = "",
        error_category: str = "",
    ) -> None:
        """Update in-memory session tie-breaker penalties (never deletes models or alters 20s cooldowns)."""
        prov = str(provider or "").strip().lower()
        mid = str(model_id or "").strip()
        key = (prov, mid)
        if succeeded:
            if key in self._session_model_penalties:
                self._session_model_penalties[key] = max(0, self._session_model_penalties[key] - 2)
            if prov in self._session_provider_penalties:
                self._session_provider_penalties[prov] = max(0, self._session_provider_penalties[prov] - 1)
            return

        code = str(http_status or "").strip()
        cat = str(error_category or "").strip()
        if code == "402" or "payment" in cat or "credit" in cat:
            self._session_model_penalties[key] = self._session_model_penalties.get(key, 0) + 10
            self._session_provider_penalties[prov] = self._session_provider_penalties.get(prov, 0) + 6
        elif code in ("404", "401", "403"):
            self._session_model_penalties[key] = self._session_model_penalties.get(key, 0) + 8
            self._session_provider_penalties[prov] = self._session_provider_penalties.get(prov, 0) + 2
        elif code in ("400", "413", "422") or cat == "context_overflow":
            self._session_model_penalties[key] = self._session_model_penalties.get(key, 0) + 6
            self._session_provider_penalties[prov] = self._session_provider_penalties.get(prov, 0) + 1
        elif code == "429" or cat == "rate_limit_429":
            self._session_model_penalties[key] = self._session_model_penalties.get(key, 0) + 4
            self._session_provider_penalties[prov] = self._session_provider_penalties.get(prov, 0) + 2
        else:
            self._session_model_penalties[key] = self._session_model_penalties.get(key, 0) + 2

    def _apply_context_and_health_tiebreak(
        self,
        candidates: List[Dict[str, Any]],
        estimated_input_tokens: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Stable sort preserving candidate order on ties while preferring:
          1. Models with sufficient context headroom (`input_limit * 0.85 >= estimated_input_tokens`).
          2. Lower session model + provider failure penalties (`402` > `404` > `400` > `429`).
        Never drops or retires any candidate.
        """
        if len(candidates) <= 1:
            return candidates

        def _tie_key(m: Dict[str, Any]) -> tuple[int, int, int]:
            prov = str(m.get("provider", "")).strip().lower()
            mid = str(m.get("id", "")).strip()
            in_lim = int(m.get("input_limit") or 0)
            fits_context = (
                0
                if (estimated_input_tokens <= 0 or in_lim <= 0 or int(in_lim * 0.85) >= estimated_input_tokens)
                else 1
            )
            m_pen = self._session_model_penalties.get((prov, mid), 0)
            p_pen = self._session_provider_penalties.get(prov, 0)
            return (fits_context, m_pen, p_pen)

        return sorted(candidates, key=_tie_key)

    def _apply_task_scorer_ranking(
        self,
        candidates: List[Dict[str, Any]],
        tier: str,
        estimated_input_tokens: int = 0,
    ) -> List[Dict[str, Any]]:
        # Pre-order by context fit and session health so equal-score (0-floor) models break ties cleanly
        pre_ordered = self._apply_context_and_health_tiebreak(
            candidates,
            estimated_input_tokens=estimated_input_tokens,
        )
        scorer_tier = self._normalize_scorer_tier(tier)
        if self.task_scorer is None or scorer_tier is None or len(pre_ordered) <= 1:
            return pre_ordered
        by_key: Dict[tuple[str, str], Dict[str, Any]] = {}
        for m in pre_ordered:
            key = (str(m.get("provider", "")), str(m.get("id", "")))
            if key not in by_key:
                by_key[key] = m
        ranked_pairs = self.task_scorer.rank_candidates(scorer_tier, list(by_key.keys()))
        seen_ranked = set()
        reordered: List[Dict[str, Any]] = []
        for pair in ranked_pairs:
            norm_pair = (str(pair[0]), str(pair[1]))
            if norm_pair in by_key and norm_pair not in seen_ranked:
                seen_ranked.add(norm_pair)
                reordered.append(by_key[norm_pair])
        for key, model_dict in by_key.items():
            if key not in seen_ranked:
                reordered.append(model_dict)
        return reordered

    def record_step_progress(self, tier: str, model_spec: str) -> Optional[int]:
        """Award +1 empirical step-progression score to `(provider, model_id)` in `tier`."""
        scorer_tier = self._normalize_scorer_tier(tier)
        if self.task_scorer is None or scorer_tier is None or ":" not in str(model_spec or ""):
            return None
        provider, model_id = str(model_spec).split(":", 1)
        provider = provider.strip()
        model_id = model_id.strip()
        if not provider or not model_id:
            return None
        return int(self.task_scorer.record_step_progress(scorer_tier, provider, model_id))

    @property
    def local_models_enabled(self) -> bool:
        return bool(getattr(self.router, "local_models_enabled", False))

    @staticmethod
    def _routing_debug_enabled() -> bool:
        return os.getenv("BROUTEGPT_ROUTING_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}

    def _write_routing_debug_event(self, event: Dict[str, Any]) -> None:
        """Append sanitized routing/API diagnostics when explicitly enabled."""
        if not self._routing_debug_enabled():
            return
        raw_path = os.getenv("BROUTEGPT_ROUTING_LOG", "broutegpt_routing_debug.jsonl")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {"timestamp": time.time(), **event}
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            print(f"[RoutingDiagnostics] Could not write {path}: {exc}", file=sys.stderr)

    def _is_cloud(self, model: Dict[str, Any]) -> bool:
        prov = str(model.get("provider", "")).strip().lower()
        if prov == "ollama":
            return False
        if model.get("image_gen"):
            return False
        mid = str(model.get("id", "")).lower()
        if any(bad in mid for bad in NON_CODING_MODEL_KEYWORDS):
            return False
        return True

    def _all_cloud_chat_models(self, vision_only: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for opt_key, items in self.router.models_by_option.items():
            if opt_key == "1":
                continue
            for m in items:
                if not m.get("chat", True) or not self._is_cloud(m):
                    continue
                if vision_only and not m.get("vision"):
                    continue
                entry = dict(m)
                entry["option"] = opt_key
                entry["eff_tps"] = float(
                    entry.get("measured_tps")
                    or entry.get("est_tps")
                    or _estimate_model_tps(entry.get("provider", ""), entry.get("id", ""))
                )
                entry["total_capacity"] = int(entry.get("input_limit", 0)) + int(entry.get("output_limit", 0))
                out.append(entry)
        return out

    def get_cloud_candidates(
        self,
        prompt: str,
        tier: str = "smart",
        system_prompt: Optional[str] = None,
        vision_only: bool = False,
        explicit_max_tokens: Optional[int] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        task_plan: Optional[Dict[str, Any]] = None
        seen: set[tuple[str, str]] = set()
        ordered: List[Dict[str, Any]] = []

        def _append_unique(items: List[Dict[str, Any]]) -> None:
            for m in items:
                if not self._is_cloud(m) or not m.get("chat", True):
                    continue
                if vision_only and not m.get("vision"):
                    continue
                key = (m["provider"], m["id"])
                if key not in seen:
                    seen.add(key)
                    ordered.append(dict(m))

        all_cloud = self._all_cloud_chat_models(vision_only=vision_only)
        lookup = {(m["provider"], m["id"]): m for m in all_cloud}

        sel_opt = getattr(self.router, "selected_option", None)
        if sel_opt == "9" and getattr(self.router, "custom_model", None):
            cm = self.router.custom_model
            key = (cm.get("provider", ""), cm.get("id", ""))
            if key in lookup:
                _append_unique([lookup[key]])
            else:
                _append_unique([{"provider": key[0], "id": key[1], "chat": True, "vision": True}])
        elif sel_opt in ("2", "3", "4", "5"):
            preferred = [m for m in all_cloud if m.get("option") == sel_opt]
            if tier == "deep":
                preferred = sorted(
                    preferred,
                    key=lambda m: (_deep_reasoning_score(m), m.get("output_limit", 0), m.get("input_limit", 0)),
                    reverse=True,
                )
            elif tier in ("speed", "fast_debug"):
                preferred = _sort_models_by_speed(preferred)
            _append_unique(preferred)

        if tier == "smart":
            is_tty = sys.stdout.isatty()
            _write_status_line("[Router] Estimating token budget & ranking cloud models...", is_tty)
            history_text = "\n".join(m.get("content", "") for m in (history or []))
            sizing_prompt = f"{history_text}\n{prompt}".strip() if history_text else prompt

            saved_ollama = self.router.models_by_option.get("1", [])
            orig_call = self.router._call_model

            def _cooldown_aware_probe(prov: str, mid: str, *a: Any, **kw: Any) -> str:
                if self.router._cooldown_until.get((prov, mid), 0.0) > time.time():
                    raise RuntimeError(f"Cooldown active for {prov}:{mid}")
                try:
                    return orig_call(prov, mid, *a, **kw)
                except Exception:
                    self.router._cooldown_until[(prov, mid)] = time.time() + 20.0
                    raise

            self.router.models_by_option["1"] = []
            self.router._call_model = _cooldown_aware_probe
            try:
                task_plan = self.router.recommend_models_for_task(
                    sizing_prompt,
                    system_prompt=system_prompt,
                    explicit_max_tokens=explicit_max_tokens,
                    quiet=True,
                )
            finally:
                self.router._call_model = orig_call
                self.router.models_by_option["1"] = saved_ollama
                _clear_status_line(is_tty)

            _append_unique(task_plan.get("ranked_candidates") or [])
            _append_unique(_sort_models_by_speed(all_cloud))

        elif tier == "deep":
            deep_sorted = sorted(
                all_cloud,
                key=lambda m: (_deep_reasoning_score(m), m.get("output_limit", 0), m.get("input_limit", 0)),
                reverse=True,
            )
            role_refs = [
                lookup[(ref.get("provider", ""), ref.get("id", ""))]
                for ref in (self.router.role_config.get("deep_synthesis") or [])
                if (ref.get("provider", ""), ref.get("id", "")) in lookup
                and "lite" not in str(ref.get("id", "")).lower()
            ]
            role_refs.sort(
                key=lambda m: (_deep_reasoning_score(m), m.get("output_limit", 0), m.get("input_limit", 0)),
                reverse=True,
            )
            deep_only = [
                m for m in deep_sorted
                if _is_deep_reasoning_model(m) and "flash-lite" not in str(m.get("id", "")).lower()
            ]
            _append_unique(role_refs)
            _append_unique(deep_only)
            if not ordered:
                _append_unique(deep_sorted)

        elif tier in ("speed", "fast_debug"):
            speed_sorted = _sort_models_by_speed(all_cloud)
            by_prov: Dict[str, List[Dict[str, Any]]] = {}
            for m in speed_sorted:
                by_prov.setdefault(str(m.get("provider", "")).lower(), []).append(m)
            interleaved: List[Dict[str, Any]] = []
            while any(by_prov.values()):
                for prov_k in list(by_prov.keys()):
                    if by_prov[prov_k]:
                        interleaved.append(by_prov[prov_k].pop(0))
            _append_unique(interleaved)

        else:
            _append_unique(_sort_models(all_cloud))

        hist_blob = "\n".join(m.get("content", "") for m in (history or []))
        est_in = _estimate_text_tokens(f"{system_prompt or ''}\n{hist_blob}\n{prompt}")
        ordered = self._apply_task_scorer_ranking(ordered, tier, estimated_input_tokens=est_in)
        return ordered, task_plan

    def get_ollama_candidates(self, vision_only: bool = False) -> List[Dict[str, Any]]:
        """Returns local Ollama models only when local models are explicitly enabled."""
        if not self.local_models_enabled:
            return []
        pool = [
            dict(m)
            for m in self.router.models_by_option.get("1", [])
            if m.get("chat", True) and (not vision_only or m.get("vision"))
        ]

        def _coder_priority(m: Dict[str, Any]) -> tuple[int, float]:
            mid = m.get("id", "").lower()
            is_coder = 0 if any(k in mid for k in ("coder", "qwen3", "qwen2.5", "llama3.1", "deepseek")) else 1
            tps = float(m.get("measured_tps") or m.get("est_tps") or _estimate_model_tps("ollama", mid))
            return (is_coder, -tps)

        return sorted(pool, key=_coder_priority)

    def get_active_input_limit(self, tier: str = "smart") -> Optional[int]:
        """Return the input_limit of the highest-priority non-cooldown candidate for `tier` without network calls."""
        now = time.time()
        all_cloud = self._all_cloud_chat_models(vision_only=False)
        if tier == "deep":
            ranked = sorted(
                all_cloud,
                key=lambda m: (_deep_reasoning_score(m), m.get("output_limit", 0), m.get("input_limit", 0)),
                reverse=True,
            )
        elif tier in ("speed", "fast_debug"):
            ranked = _sort_models_by_speed(all_cloud)
        else:
            ranked = _sort_models(all_cloud)

        ranked = self._apply_task_scorer_ranking(ranked, tier)

        for m in ranked:
            if (
                self.router._cooldown_until.get((m["provider"], m["id"]), 0.0) <= now
                and int(m.get("input_limit") or 0) > 0
            ):
                return int(m["input_limit"])

        for m in self.get_ollama_candidates(vision_only=False):
            if int(m.get("input_limit") or 0) > 0:
                return int(m["input_limit"])
        return None

    def _ensure_ollama_running(self) -> None:
        """Starts `ollama serve` in the background on macOS if last-resort fallback is triggered."""
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            return
        try:
            resp = requests.get("http://localhost:11434/api/tags", timeout=1.5)
            if resp.ok:
                return
        except Exception:
            pass
        try:
            subprocess.Popen(
                [ollama_bin, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            for _ in range(6):
                time.sleep(0.5)
                try:
                    if requests.get("http://localhost:11434/api/tags", timeout=1.0).ok:
                        return
                except Exception:
                    continue
        except Exception:
            pass

    def _supports_native_tools(self, provider: str, model_id: str) -> bool:
        prov = provider.strip().lower()
        mid = model_id.strip().lower()
        if prov == "ollama":
            return False
        if prov == "gemini" and "gemma" in mid:
            return False
        return prov in ("gemini", "groq", "openrouter", "nvidia", "huggingface")

    def _try_candidate_list(
        self,
        candidates: List[Dict[str, Any]],
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
        task_plan: Optional[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]],
        validator: Optional[Callable[[str], Optional[str]]],
        image_paths: Optional[List[str]],
        stage_label: str,
        native_tools: Optional[List[Dict[str, Any]]] = None,
        tier_name: str = "smart",
        query_start_time: Optional[float] = None,
        prior_reroutes: int = 0,
    ) -> tuple[Optional[str], Optional[str], List[str]]:


        now = time.time()
        active = [
            m for m in candidates
            if self.router._cooldown_until.get((m["provider"], m["id"]), 0.0) <= now
        ]
        self._write_routing_debug_event({
            "event": "candidate_filter",
            "stage": stage_label,
            "candidate_count": len(candidates),
            "active_count": len(active),
            "candidates": [
                {
                    "provider": m.get("provider"),
                    "model": m.get("id"),
                    "model_cooldown_remaining_sec": max(0.0, round(self.router._cooldown_until.get((m.get("provider"), m.get("id")), 0.0) - now, 2)),
                    "active": m in active,
                }
                for m in candidates
            ],
        })
        if not active:
            return None, None, [f"[{stage_label}] All {len(candidates)} candidate(s) currently in cooldown."]

        is_tty = sys.stdout.isatty()
        errors: List[str] = []
        prev_attempted_model: Optional[str] = None
        q_start = query_start_time if query_start_time is not None else time.perf_counter()
        hist_text_shared = "\n".join(m.get("content", "") for m in (history or []))
        total_active = len(active)
        remaining = list(active)
        idx = 0

        while remaining:
            idx += 1
            model = remaining.pop(0)
            prov = model["provider"]
            mid = model["id"]
            est_input_tokens = _estimate_text_tokens(f"{system_prompt or ''}\n{hist_text_shared}\n{prompt}")

            effective_prompt = prompt
            if prev_attempted_model is not None and self.hook_engine is not None:
                sw_res = self.hook_engine.dispatch(
                    "PreModelSwitch",
                    {
                        "from_model": prev_attempted_model,
                        "to_model": f"{prov}:{mid}",
                        "stage": stage_label,
                        "attempt": idx,
                        "previous_error": errors[-1][:300] if errors else "",
                    },
                )
                if sw_res.blocked:
                    errors.append(f"{prov}:{mid} -> Blocked by PreModelSwitch hook: {sw_res.block_reason}")
                    prev_attempted_model = f"{prov}:{mid}"
                    continue
                if sw_res.additional_context:
                    effective_prompt = f"{prompt}\n\n[PreModelSwitch additionalContext]\n{sw_res.additional_context}"

            eff_max = max_tokens
            if task_plan is not None:
                target_out = max_tokens or max(int(task_plan["safe_output_tokens"]), 4096)
                out_lim = int(model.get("output_limit") or target_out)
                eff_max = min(target_out, out_lim)

            t0 = time.perf_counter()
            _write_status_line(
                f"[Routing:{stage_label}] Trying {idx}/{len(active)}: {prov}:{mid} ...",
                is_tty,
            )
            try:
                cand_tools = native_tools if (native_tools and self._supports_native_tools(prov, mid)) else None

                def _invoke_model(tool_defs: Optional[List[Dict[str, Any]]], variant: str) -> str:
                    tool_prompt_mode = "native_functions" if tool_defs is not None else (
                        "json_actions" if native_tools is not None else "unchanged"
                    )
                    request_system_prompt = (
                        _compose_build_tool_system_prompt(
                            system_prompt,
                            native_tools_enabled=(tool_defs is not None),
                            provider=prov,
                            model_id=mid,
                        )
                        if native_tools is not None
                        else system_prompt
                    )
                    request_meta = {
                        "event": "api_attempt",
                        "stage": stage_label,
                        "candidate_index": idx,
                        "candidate_count": len(active),
                        "provider": prov,
                        "model": mid,
                        "request_variant": variant,
                        "native_tools_enabled": bool(tool_defs),
                        "native_tool_count": len(tool_defs or []),
                        "temperature": temperature,
                        "max_tokens": eff_max,
                        "prompt_chars": len(effective_prompt),
                        "system_prompt_chars": len(request_system_prompt or ""),
                        "tool_prompt_mode": tool_prompt_mode,
                        "history_message_count": len(history or []),
                        "history_roles": [str(m.get("role", "")) for m in (history or [])],
                        "history_chars": sum(len(str(m.get("content", ""))) for m in (history or [])),
                    }
                    try:
                        if tool_defs is not None:
                            result = self.router._call_model(
                                prov,
                                mid,
                                effective_prompt,
                                request_system_prompt,
                                None,
                                temperature,
                                eff_max,
                                image_paths=image_paths,
                                history=history,
                                native_tools=tool_defs,
                            )
                        else:
                            result = self.router._call_model(
                                prov,
                                mid,
                                effective_prompt,
                                request_system_prompt,
                                None,
                                temperature,
                                eff_max,
                                image_paths=image_paths,
                                history=history,
                            )
                    except Exception as request_exc:
                        request_meta.update({
                            "status": "error",
                            "error_type": type(request_exc).__name__,
                            "error": str(request_exc)[:5000],
                            "http_status": getattr(request_exc, "status_code", None),
                            "endpoint": getattr(request_exc, "endpoint", None),
                            "request_id": getattr(request_exc, "request_id", None),
                            "response_body": getattr(request_exc, "response_body", None),
                        })
                        self._write_routing_debug_event(request_meta)
                        raise
                    request_meta.update({"status": "ok", "response_chars": len(result or "")})
                    self._write_routing_debug_event(request_meta)
                    return result

                try:
                    text = _invoke_model(cand_tools, "native_tools" if cand_tools is not None else "plain")
                except Exception as tool_exc:
                    tool_http_status = getattr(tool_exc, "status_code", None)
                    # For structured HTTP failures, preserve the old retry policy based on
                    # 400/422 only. Do not trigger a tool retry just because a 5xx response
                    # body happens to contain words such as "tool" or "unsupported".
                    should_retry_without_tools = (
                        tool_http_status in (400, 422)
                        if tool_http_status is not None
                        else any(
                            k in str(tool_exc).lower()
                            for k in ("tool", "function", "400", "422", "unsupported", "invalid")
                        )
                    )
                    if cand_tools is not None and should_retry_without_tools:
                        retry_status, retry_cat = _classify_feedback_error(tool_exc)
                        self._append_model_api_feedback(
                            tier=tier_name,
                            stage=stage_label,
                            attempt_index=idx,
                            provider=prov,
                            model_id=mid,
                            outcome="native_tools_retry",
                            http_status=retry_status,
                            error_category=retry_cat,
                            input_tokens=est_input_tokens,
                            output_tokens=0,
                            attempt_duration_sec=time.perf_counter() - t0,
                            cumulative_reroute_time_sec=time.perf_counter() - q_start,
                            reroutes_before_event=prior_reroutes + len(errors),
                            reroute_reason=str(tool_exc),
                        )
                        self._write_routing_debug_event({
                            "event": "native_tools_retry",
                            "stage": stage_label,
                            "provider": prov,
                            "model": mid,
                            "reason": str(tool_exc)[:1500],
                            "retry_variant": "plain_without_tools",
                        })
                        text = _invoke_model(None, "plain_without_tools_retry")
                    else:
                        raise

                if any(
                    text.count(text[i : i + 25]) > 8
                    for i in range(0, min(len(text), 4000), 25)
                    if len(text[i : i + 25].strip()) >= 15
                ):
                    raise ValueError("Degenerate substring repetition loop detected")

                if validator is not None:
                    val_err = validator(text)
                    if val_err:
                        self._write_routing_debug_event({
                            "event": "output_validation_failure",
                            "stage": stage_label,
                            "provider": prov,
                            "model": mid,
                            "validator_error": str(val_err)[:2000],
                            "response_chars": len(text or ""),
                            "output_preview": (text or "")[:1600],
                        })
                        raise ValueError(f"Validator rejected output: {val_err}")

                elapsed = round(time.perf_counter() - t0, 2)
                usage = getattr(self.router, "last_call_usage", None) or {}
                api_p = int(usage.get("prompt_tokens") or 0)
                api_c = int(usage.get("completion_tokens") or 0)
                if api_p > 0 or api_c > 0:
                    p_tokens, c_tokens, tok_src = api_p, api_c, "api"
                else:
                    p_tokens = est_input_tokens
                    c_tokens = _estimate_text_tokens(text)
                    tok_src = "estimated"
                total_reroutes = prior_reroutes + len(errors)
                self._record_session_health(prov, mid, succeeded=True)
                self._append_model_api_feedback(
                    tier=tier_name,
                    stage=stage_label,
                    attempt_index=idx,
                    provider=prov,
                    model_id=mid,
                    outcome="success_after_reroute" if total_reroutes > 0 else "success",
                    http_status="",
                    error_category="none",
                    input_tokens=p_tokens,
                    output_tokens=c_tokens,
                    attempt_duration_sec=time.perf_counter() - t0,
                    cumulative_reroute_time_sec=time.perf_counter() - q_start,
                    reroutes_before_event=total_reroutes,
                    reroute_reason="",
                )
                self.call_log.append({
                    "timestamp": time.time(),
                    "stage": stage_label,
                    "model": f"{prov}:{mid}",
                    "status": "ok",
                    "latency_sec": elapsed,
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "token_source": tok_src,
                })

                # Erase all transient routing/fallback status text and print only the winning model
                _clear_status_line(is_tty)
                reroute_badge = f" (rerouted after {len(errors)} fallback{'s' if len(errors) != 1 else ''})" if errors else ""
                print(f"[Model:{stage_label}] {prov}:{mid} ({elapsed}s){reroute_badge}")
                return text, f"{prov}:{mid}", errors

            except Exception as exc:
                err_str = str(exc)
                elapsed = round(time.perf_counter() - t0, 2)
                http_code, err_cat = _classify_feedback_error(exc)
                self._record_session_health(
                    prov,
                    mid,
                    succeeded=False,
                    http_status=http_code,
                    error_category=err_cat,
                )
                self._append_model_api_feedback(
                    tier=tier_name,
                    stage=stage_label,
                    attempt_index=idx,
                    provider=prov,
                    model_id=mid,
                    outcome="rerouted_error",
                    http_status=http_code,
                    error_category=err_cat,
                    input_tokens=est_input_tokens,
                    output_tokens=0,
                    attempt_duration_sec=time.perf_counter() - t0,
                    cumulative_reroute_time_sec=time.perf_counter() - q_start,
                    reroutes_before_event=prior_reroutes + len(errors),
                    reroute_reason=err_str,
                )
                self.router._cooldown_until[(prov, mid)] = time.time() + 20.0

                self._write_routing_debug_event({
                    "event": "fallback_decision",
                    "stage": stage_label,
                    "provider": prov,
                    "model": mid,
                    "error_type": type(exc).__name__,
                    "http_status": getattr(exc, "status_code", None),
                    "error": err_str[:5000],
                    "cooldown_action": "model_cooldown_20s",
                })

                self.call_log.append({
                    "timestamp": time.time(),
                    "stage": stage_label,
                    "model": f"{prov}:{mid}",
                    "status": "error",
                    "error": err_str[:5000],
                    "http_status": getattr(exc, "status_code", None),
                    "request_id": getattr(exc, "request_id", None),
                    "endpoint": getattr(exc, "endpoint", None),
                    "response_body": getattr(exc, "response_body", None),
                    "latency_sec": elapsed,
                })
                prev_attempted_model = f"{prov}:{mid}"
                errors.append(f"{prov}:{mid} -> {err_str}")
                if remaining:
                    remaining = self._apply_context_and_health_tiebreak(
                        remaining,
                        estimated_input_tokens=est_input_tokens,
                    )
                short_err = err_str.splitlines()[0][:65]
                _write_status_line(
                    f"[Fallback:{stage_label}] {prov}:{mid} ({short_err}) -> trying {idx + 1}/{total_active}...",
                    is_tty,
                )

        _clear_status_line(is_tty)
        return None, None, errors

    def query_autonomous(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        tier: str = "smart",
        temperature: float = 0.15,
        max_tokens: Optional[int] = None,
        history: Optional[List[Dict[str, str]]] = None,
        validator: Optional[Callable[[str], Optional[str]]] = None,
        image_paths: Optional[List[str]] = None,
        use_native_tools: bool = False,
    ) -> tuple[str, str]:
        tool_defs: Optional[List[Dict[str, Any]]] = None
        if use_native_tools:
            from .tool_schemas import AGENT_TOOL_SPECS

            tool_defs = AGENT_TOOL_SPECS
        """
        Zero-question autonomous query:
          1. Exhausts all active cloud models for the selected tier.
          2. Only if EVERY cloud candidate fails or is in cooldown, falls back to local Ollama.
        """
        self.last_winning_tier = None
        self.last_winning_model = None
        query_t0 = time.perf_counter()
        vision_only = bool(image_paths)
        cloud_list, task_plan = self.get_cloud_candidates(
            prompt=prompt,
            tier=tier,
            system_prompt=system_prompt,
            vision_only=vision_only,
            explicit_max_tokens=max_tokens,
            history=history,
        )

        text, used_model, cloud_errors = self._try_candidate_list(
            candidates=cloud_list,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            task_plan=task_plan,
            history=history,
            validator=validator,
            image_paths=image_paths,
            stage_label=f"CLOUD:{tier}",
            native_tools=tool_defs,
            tier_name=tier,
            query_start_time=query_t0,
            prior_reroutes=0,
        )
        if text is not None and used_model is not None:
            self.last_winning_tier = tier
            self.last_winning_model = used_model
            return text, used_model

        print(
            f"[Cloud Exhausted] All {len(cloud_list)} cloud candidate(s) exhausted — "
            "running Reconfiguration Drive (r) and resuming cloud routing automatically..."
        )
        self.router._cooldown_until.clear()
        self.router.discover_and_cache_models()
        refreshed_cloud_list, refreshed_plan = self.get_cloud_candidates(
            prompt=prompt,
            tier=tier,
            system_prompt=system_prompt,
            vision_only=vision_only,
            explicit_max_tokens=max_tokens,
            history=history,
        )
        text, used_model, reconfig_errors = self._try_candidate_list(
            candidates=refreshed_cloud_list,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            task_plan=refreshed_plan,
            history=history,
            validator=validator,
            image_paths=image_paths,
            stage_label=f"CLOUD:{tier}:RECONFIGURED",
            native_tools=tool_defs,
            tier_name=tier,
            query_start_time=query_t0,
            prior_reroutes=len(cloud_errors),
        )
        if text is not None and used_model is not None:
            self.last_winning_tier = tier
            self.last_winning_model = used_model
            return text, used_model

        combined_cloud_errors = cloud_errors + reconfig_errors
        ollama_list = self.get_ollama_candidates(vision_only=vision_only)
        if not ollama_list:
            local_note = (
                "local models are disabled by default (pass --local-models or press 'l' in CLI to enable)"
                if not self.local_models_enabled
                else "no local Ollama models are available"
            )
            raise RuntimeError(
                f"All eligible cloud models remained exhausted after Reconfiguration Drive and {local_note}.\n"
                + "\n".join(combined_cloud_errors[-10:])
            )

        print(
            f"[Fallback -> Local Ollama] Reconfigured cloud pool exhausted ({len(refreshed_cloud_list)} models) -> "
            f"trying local Ollama ({len(ollama_list)} model(s))..."
        )
        self._ensure_ollama_running()
        text, used_model, ollama_errors = self._try_candidate_list(
            candidates=ollama_list,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            task_plan=None,
            history=history,
            validator=validator,
            image_paths=image_paths,
            stage_label="OLLAMA:LAST_RESORT",
            tier_name=tier,
            query_start_time=query_t0,
            prior_reroutes=len(combined_cloud_errors),
        )
        if text is not None and used_model is not None:
            self.last_winning_tier = tier
            self.last_winning_model = used_model
            return text, used_model

        raise RuntimeError(
            "Both reconfigured cloud pool and local Ollama models failed:\n"
            + "\n".join((combined_cloud_errors[-5:] + ollama_errors[-5:]))
        )
