import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

VALID_TIERS = ("speed", "deep")
CandidateItem = Union[Tuple[str, str], Dict[str, Any]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_key(provider: str, model_id: str) -> str:
    return f"{str(provider).strip()}:{str(model_id).strip()}"


def _extract_provider_model(item: CandidateItem) -> Tuple[str, str]:
    if isinstance(item, tuple) and len(item) >= 2:
        return str(item[0]).strip(), str(item[1]).strip()
    if isinstance(item, dict):
        provider = str(item.get("provider") or "").strip()
        model_id = str(item.get("id") or item.get("model_id") or "").strip()
        return provider, model_id
    raise ValueError(f"Unsupported candidate format: {item!r}")


class TaskModelScorer:
    """Task-isolated, tier-separated empirical +1/-1 model ranking store."""

    def __init__(
        self,
        project_dir: Union[str, Path],
        reset: bool = False,
        models_by_tier: Optional[Dict[str, Sequence[CandidateItem]]] = None,
    ) -> None:
        self.project_root = Path(project_dir).expanduser().resolve()
        self.state_dir = self.project_root / ".broutegpt"
        self.store_path = self.state_dir / "task_model_scores.json"
        self.state: Dict[str, Any] = self._load_or_init(
            reset=reset,
            models_by_tier=models_by_tier,
        )

    def _default_state(self) -> Dict[str, Any]:
        now = _utc_now_iso()
        return {
            "schema_version": "1.0",
            "project_dir": str(self.project_root),
            "created_at": now,
            "updated_at": now,
            "models_snapshot": {
                "speed": [],
                "deep": [],
            },
            "scores": {
                "speed": {},
                "deep": {},
            },
        }

    def _validate_tier(self, tier: str) -> str:
        normalized = str(tier or "").strip().lower()
        if normalized not in VALID_TIERS:
            raise ValueError(
                f"Invalid tier {tier!r}; expected one of {VALID_TIERS}"
            )
        return normalized

    def _load_or_init(
        self,
        reset: bool,
        models_by_tier: Optional[Dict[str, Sequence[CandidateItem]]],
    ) -> Dict[str, Any]:
        state = self._default_state()
        if not reset and self.store_path.is_file():
            try:
                loaded = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state["created_at"] = loaded.get("created_at") or state["created_at"]
                    loaded_snap = loaded.get("models_snapshot")
                    if isinstance(loaded_snap, dict):
                        for t in VALID_TIERS:
                            if isinstance(loaded_snap.get(t), list):
                                state["models_snapshot"][t] = list(loaded_snap[t])
                    loaded_scores = loaded.get("scores")
                    if isinstance(loaded_scores, dict):
                        for t in VALID_TIERS:
                            tier_map = loaded_scores.get(t)
                            if isinstance(tier_map, dict):
                                state["scores"][t] = {
                                    str(k): int(v) for k, v in tier_map.items()
                                }
            except Exception:
                state = self._default_state()

        if models_by_tier:
            self._register_models_into_state(state, models_by_tier)

        self._atomic_save(state)
        return state

    def _register_models_into_state(
        self,
        state: Dict[str, Any],
        models_by_tier: Dict[str, Sequence[CandidateItem]],
    ) -> None:
        for raw_tier, items in models_by_tier.items():
            if raw_tier not in VALID_TIERS:
                continue
            seen = set(state["models_snapshot"][raw_tier])
            for item in items:
                provider, model_id = _extract_provider_model(item)
                if not provider or not model_id:
                    continue
                key = _model_key(provider, model_id)
                if key not in seen:
                    state["models_snapshot"][raw_tier].append(key)
                    seen.add(key)
                state["scores"][raw_tier].setdefault(key, 0)

    def _atomic_save(self, state: Dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = _utc_now_iso()
        payload = json.dumps(state, indent=2, sort_keys=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_task_scores_",
            suffix=".json",
            dir=str(self.state_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.store_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def sync_models(
        self,
        models_by_tier: Dict[str, Sequence[CandidateItem]],
    ) -> None:
        self._register_models_into_state(self.state, models_by_tier)
        self._atomic_save(self.state)

    def get_score(self, tier: str, provider: str, model_id: str) -> int:
        t = self._validate_tier(tier)
        key = _model_key(provider, model_id)
        return int(self.state["scores"][t].get(key, 0))

    def record_step_progress(
        self,
        tier: str,
        provider: str,
        model_id: str,
    ) -> int:
        """Award +1 strictly in the specified tier ('speed' or 'deep') for this task (capped at +10)."""
        t = self._validate_tier(tier)
        key = _model_key(provider, model_id)
        if key not in self.state["models_snapshot"][t]:
            self.state["models_snapshot"][t].append(key)
        current = int(self.state["scores"][t].get(key, 0))
        updated = min(10, max(1, current + 1))
        self.state["scores"][t][key] = updated
        self._atomic_save(self.state)
        return updated

    def record_step_failure(
        self,
        tier: str,
        provider: str,
        model_id: str,
        penalty: int = 1,
    ) -> int:
        """Demote a previously rewarded model in the specified tier without dropping below 0."""
        t = self._validate_tier(tier)
        key = _model_key(provider, model_id)
        if key not in self.state["models_snapshot"][t]:
            self.state["models_snapshot"][t].append(key)
        current = int(self.state["scores"][t].get(key, 0))
        step_pen = max(1, int(penalty))
        updated = max(0, current - step_pen)
        self.state["scores"][t][key] = updated
        self._atomic_save(self.state)
        return updated

    def rank_candidates(
        self,
        tier: str,
        candidates: Sequence[CandidateItem],
    ) -> List[CandidateItem]:
        """Order candidates strictly by descending task-tier score, preserving tie order."""
        t = self._validate_tier(tier)
        tier_scores = self.state["scores"][t]

        def _score_key(item: CandidateItem) -> int:
            provider, model_id = _extract_provider_model(item)
            return -int(tier_scores.get(_model_key(provider, model_id), 0))

        return sorted(list(candidates), key=_score_key)

