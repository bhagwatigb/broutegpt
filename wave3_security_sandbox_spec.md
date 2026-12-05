# BrouteGPT v0.3.0 — Wave 3 Specification (DP-091..DP-100 / DP 159..DP 164)
## Target Modules
- `broutegpt_agent/permissions.py`
- `broutegpt_agent/terminal_executor.py`
- `broutegpt_agent/dp_orchestrator.py`

## Protected Routing & Repo Invariants (STRICT)
1. `MAX_COOLDOWN_SECONDS = 20.0` in `broutegpt_core/router.py` must remain unchanged.
2. Zero permanent model or provider retirement; `local_models_enabled=False` by default.
3. Use standard-library `unittest` only in `verify_dp159.py..verify_dp164.py` (no `pytest`).
4. Never include static provider key prefixes (`gsk_`, `sk-or-v1-`, `hf_`, `nvapi-`) in source or test files; construct synthetic keys via runtime string concatenation.
5. `python3 verify_routing_cooldowns.py` MUST exit `0` after every single DP.

## Parallel DAG Wave Structure
- **Wave 1 (Parallel Worktrees — Disjoint Files):**
  - `DP 159` (`broutegpt_agent/permissions.py`, `verify_dp159.py`): `DEFAULT_SENSITIVE_PATH_PATTERNS` denylist enforcement in `PermissionPolicy.evaluate()` + `PermissionPolicy.explain_decision(action_obj)`.
  - `DP 162` (`broutegpt_agent/terminal_executor.py`, `verify_dp162.py`): `_scrub_child_env()` stripping all `PROVIDER_SPECS` env vars, `_redact_secrets` on `stdout`/`stderr` in `TerminalExecutor.run()`, and `TerminalExecutor.get_sandbox_status()`.
- **Wave 2:** `DP 160` (`broutegpt_agent/permissions.py`, `verify_dp160.py`): Layered global `~/.broutegpt/settings.json` (`global_settings_path` init param defaulting to `None`) + project `.broutegpt/settings.json` merge preserving deny precedence, `.broutegpt/permission_audit.jsonl` logging, and `PermissionPolicy.get_audit_summary()`.
- **Wave 3:** `DP 161` (`broutegpt_agent/permissions.py`, `verify_dp161.py`): Extract nested `$(...)` and backtick subshells in `split_shell_commands()`, catch `sh/bash/zsh -c`, `eval`, `python -c` destructive payloads, and workspace path escapes in `classify_destructive_command()`.
- **Wave 4:** `DP 163` (`broutegpt_agent/permissions.py`, `broutegpt_agent/dp_orchestrator.py`, `verify_dp163.py`): `ApprovalBroker.reset_invocation(invocation_id)` & `get_grant_stats()`, plus `DPOrchestrator` emitting `sandbox_status` at run start and `permission_denied` events with `source_layer` / `matched_rule`.
- **Wave 5:** `DP 164` (`verify_dp164.py`): End-to-end Wave 3 + baseline regression gate running `verify_dp159.py`..`verify_dp163.py`, `verify_dp1.py`, `verify_dp148.py`, and `verify_routing_cooldowns.py`.

