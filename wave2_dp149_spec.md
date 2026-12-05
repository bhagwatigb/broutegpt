# DP 149 Specification — CheckpointManager Concurrency, Integrity & Worktree Pruning
## Target Files
- `broutegpt_agent/checkpoint_manager.py` (already contains `RLock`, `verify_manifest_integrity()`, `prune_stale_worktrees()` — preserve existing implementation)
- `verify_dp149.py` (standard-library `unittest` only, NO `pytest`)

## Exact Implementation & Verification Contract
1. Verify `CheckpointManager` in `broutegpt_agent/checkpoint_manager.py` provides:
   - `self._lock = threading.RLock()` guarding manifest and record mutations.
   - `verify_manifest_integrity() -> Dict[str, Any]` validating checkpoint records and commit hashes.
   - `prune_stale_worktrees() -> List[str]` cleaning orphaned worktree directories under `.broutegpt/worktrees/`.
2. Write `verify_dp149.py` using `unittest` and `tempfile.TemporaryDirectory()` (never relative temp folders or `pytest`), testing:
   - Concurrent `capture()` / `get_dp_checkpoint_summary()` calls across threads without race errors.
   - `verify_manifest_integrity()` returning a valid status dict on clean checkpoints and flagging corrupted entries.
   - `prune_stale_worktrees()` removing stale directories under `.broutegpt/worktrees/`.
3. Run `python3 verify_dp149.py` (or call `dp_complete` directly) once `verify_dp149.py` is written.

