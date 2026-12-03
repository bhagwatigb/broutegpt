"""Universal Routing Bridge for external Python projects.

Exposes ``UniversalBrouteBridge`` and ``create_bridge(...)`` so external pipelines
(such as ``jgeebils_notes_pipeline``, ``TRADEBOT``, or ``PlantCyc++``) can route
LLM calls through ``CloudFirstRouter`` + ``FreeLLMRouter`` with:
  - 20s-max per-model cooldowns (``MAX_COOLDOWN_SECONDS = 20.0``)
  - Zero permanent model or provider retirement
  - Automatic Reconfiguration Drive (``r``) resumption on cloud exhaustion
  - Opt-in local Ollama fallback (disabled by default: ``local_models_enabled=False``)
  - Task-isolated empirical ranking via ``TaskModelScorer`` (``task_model_scores.json``)
  - Persistent per-call CSV telemetry (``model_api_feedback.csv``)
  - Domain output validation with automatic rerouting on validator rejection
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from broutegpt_agent.router_adapter import CloudFirstRouter
from broutegpt_agent.task_model_scorer import TaskModelScorer
from broutegpt_core.config import _redact_secrets, load_all_api_keys
from broutegpt_core.router import FreeLLMRouter, MAX_COOLDOWN_SECONDS

DEFAULT_BROUTEGPT_HOME = Path(__file__).resolve().parent.parent


def _sanitize_task_slug(task_type: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (task_type or "default").strip()).strip("_")
    return cleaned or "default"


class UniversalBrouteBridge:
    """Reusable smart routing bridge wrapping ``CloudFirstRouter`` and ``FreeLLMRouter``."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        task_type: str = "default",
        *,
        broutegpt_home: str | Path | None = None,
        env_path: str | Path | None = None,
        cache_path: str | Path | None = None,
        timeout: int = 25,
        local_models_enabled: bool = False,
        force_refresh: bool = False,
        default_tier: str = "deep",
        reset_scores: bool = False,
    ) -> None:
        self.broutegpt_home = Path(broutegpt_home or DEFAULT_BROUTEGPT_HOME).expanduser().resolve()
        self.project_dir = Path(project_dir or os.getcwd()).expanduser().resolve()
        self.task_type = _sanitize_task_slug(task_type)
        self.timeout = int(timeout)
        self.local_models_enabled = bool(local_models_enabled)
        self.default_tier = str(default_tier or "deep").strip() or "deep"

        self.env_path = self._resolve_env_path(env_path)
        self.cache_path = self._resolve_cache_path(cache_path)

        # Load layered keys (project .env overrides broutegpt_home .env without mutating existing os.environ)
        home_env = self.broutegpt_home / ".env"
        if home_env.is_file() and Path(self.env_path).resolve() != home_env.resolve():
            load_all_api_keys(str(home_env))
        load_all_api_keys(str(self.env_path))

        # Isolate per-task scorer and feedback CSV under <project_dir>/.broutegpt/
        self.state_dir = self.project_dir / ".broutegpt"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self.task_type == "default":
            self.task_dir = self.state_dir
        else:
            self.task_dir = self.state_dir / "tasks" / self.task_type
            self.task_dir.mkdir(parents=True, exist_ok=True)

        self.feedback_csv_path = self.state_dir / "model_api_feedback.csv"
        self.scorer = TaskModelScorer(project_dir=self.task_dir, reset=reset_scores)

        self.router = FreeLLMRouter(
            env_path=str(self.env_path),
            cache_path=str(self.cache_path),
            force_refresh=force_refresh,
            timeout=self.timeout,
            local_models_enabled=self.local_models_enabled,
        )
        # Enforce invariant attributes explicitly
        self.router.local_models_enabled = self.local_models_enabled
        self.router.timeout = self.timeout

        self.adapter = CloudFirstRouter(
            router=self.router,
            local_models_enabled=self.local_models_enabled,
            task_scorer=self.scorer,
            feedback_csv_path=self.feedback_csv_path,
        )
        self.adapter.set_feedback_context(run_mode=f"bridge:{self.task_type}")
        self._query_count = 0

    def _resolve_env_path(self, env_path: str | Path | None) -> Path:
        if env_path is not None:
            return Path(env_path).expanduser().resolve()
        project_env = self.project_dir / ".env"
        if project_env.is_file():
            return project_env
        home_env = self.broutegpt_home / ".env"
        if home_env.is_file():
            return home_env
        return project_env

    def _resolve_cache_path(self, cache_path: str | Path | None) -> Path:
        if cache_path is not None:
            return Path(cache_path).expanduser().resolve()
        project_cache = self.project_dir / ".free_models_cache.json"
        if project_cache.is_file():
            return project_cache
        return self.broutegpt_home / ".free_models_cache.json"

    @staticmethod
    def _normalize_tier(tier: Optional[str]) -> str:
        raw = str(tier or "deep").strip().lower()
        if raw in ("10", "opt10", "option10", "option_10", "smart_task", "task_sized"):
            return "smart"
        if raw in ("deep", "speed", "max_context", "smart"):
            return raw
        return raw or "deep"

    def query(
        self,
        user_prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = 8192,
        tier: Optional[str] = None,
        validator: Optional[Callable[[str], Optional[str]]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        image_paths: Optional[List[str]] = None,
        use_native_tools: bool = False,
    ) -> Tuple[str, str]:
        """Route ``user_prompt`` through ``CloudFirstRouter`` and return ``(reply, model_used)``.

        If ``validator(reply)`` returns a non-empty error string, ``CloudFirstRouter``
        treats the response as a quality/schema rejection, records the penalty in
        ``TaskModelScorer`` + ``model_api_feedback.csv``, applies cooldown, and
        automatically reroutes to the next ranked candidate.
        """
        self._query_count += 1
        resolved_tier = self._normalize_tier(tier or self.default_tier)
        self.adapter.set_feedback_context(
            step=self._query_count,
            run_mode=f"bridge:{self.task_type}",
        )
        try:
            reply, model_used = self.adapter.query_autonomous(
                prompt=user_prompt,
                system_prompt=system_prompt,
                tier=resolved_tier,
                temperature=temperature,
                max_tokens=max_tokens,
                history=history,
                validator=validator,
                image_paths=image_paths,
                use_native_tools=use_native_tools,
            )
            if ":" in str(model_used):
                prov, mid = str(model_used).split(":", 1)
                scorer_tier = self.adapter._normalize_scorer_tier(resolved_tier) or "deep"
                try:
                    self.scorer.record_step_progress(scorer_tier, prov, mid)
                except Exception:
                    pass
            return reply, model_used
        except Exception as exc:
            safe_msg = _redact_secrets(str(exc))
            raise RuntimeError(safe_msg) from None

    def get_diagnostics(self) -> Dict[str, Any]:
        """Return non-secret bridge configuration and telemetry paths."""
        return {
            "broutegpt_home": str(self.broutegpt_home),
            "project_dir": str(self.project_dir),
            "task_type": self.task_type,
            "env_path": str(self.env_path),
            "cache_path": str(self.cache_path),
            "timeout": self.timeout,
            "local_models_enabled": self.local_models_enabled,
            "max_cooldown_seconds": MAX_COOLDOWN_SECONDS,
            "default_tier": self.default_tier,
            "scores_path": str(getattr(self.scorer, "scores_path", self.task_dir / "task_model_scores.json")),
            "feedback_csv_path": str(self.feedback_csv_path),
            "query_count": self._query_count,
        }


def create_bridge(
    project_dir: str | Path | None = None,
    task_type: str = "default",
    *,
    broutegpt_home: str | Path | None = None,
    env_path: str | Path | None = None,
    cache_path: str | Path | None = None,
    timeout: int = 25,
    local_models_enabled: bool = False,
    force_refresh: bool = False,
    default_tier: str = "deep",
    reset_scores: bool = False,
) -> UniversalBrouteBridge:
    """Convenience factory returning a configured ``UniversalBrouteBridge`` instance."""
    return UniversalBrouteBridge(
        project_dir=project_dir,
        task_type=task_type,
        broutegpt_home=broutegpt_home,
        env_path=env_path,
        cache_path=cache_path,
        timeout=timeout,
        local_models_enabled=local_models_enabled,
        force_refresh=force_refresh,
        default_tier=default_tier,
        reset_scores=reset_scores,
    )


__all__ = [
    "UniversalBrouteBridge",
    "create_bridge",
]

