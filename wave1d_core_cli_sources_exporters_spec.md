# BrouteGPT v0.3.0 — Wave 1D Specification (DP-031..DP-035 / DP 139..DP 148)
## Target Modules
- `broutegpt_core/cli.py`
- `broutegpt_core/sources.py`
- `broutegpt_core/exporters.py`
- `broutegpt_core/__init__.py`
- `broutegpt.py` (backward-compatible re-exports only)

## Protected Routing Invariants (STRICT — DO NOT BREAK)
1. `MAX_COOLDOWN_SECONDS = 20.0` in `broutegpt_core/router.py` must remain unchanged.
2. Zero permanent model or provider retirement on transient errors.
3. Local Ollama models disabled by default (`local_models_enabled=False` unless `--local-models` or `BROUTEGPT_LOCAL_MODELS=1`).
4. Automatic Reconfiguration Drive (`r`) resumption on total cloud exhaustion.
5. `python3 verify_routing_cooldowns.py` MUST exit `0` after every single DP.
6. Never include literal provider key prefixes (`gsk_`, `sk-or-v1-`, `hf_`, `nvapi-`) as static strings in source or test files; build synthetic test keys via runtime string concatenation.

## Micro-DP Deliverables (10 DPs)
1. **DP-031a (`cli.py` Doctor & Config Diagnostics Integration)**:
   - Wire `--doctor` and `--doctor --json` in `broutegpt_core/cli.py` to include `get_config_diagnostics()` from `broutegpt_core/config.py` (configured providers, masked key previews, `local_models_enabled` default status, sandbox availability, and cache health without leaking secrets).
   - Add `verify_dp139.py` asserting clean import, `--doctor --json` structure, and `verify_routing_cooldowns.py` exit `0`.
2. **DP-031b (`cli.py` Behavioral Test for Doctor & Bare/Print Flags)**:
   - Add `verify_dp140.py` testing `--doctor --json` secret redaction and `--bare` / `--print` / `--output-format json` non-interactive behavior, plus `verify_routing_cooldowns.py` exit `0`.
3. **DP-032a (`cli.py` Startup Menu Options 1–10 & Custom Model Rerouting)**:
   - Audit and harden startup menu selection/dispatch helpers in `broutegpt_core/cli.py` for Options 1–5, Option 6 (Top-10 token limit comparison), Option 7 (Top-10 ranked-list fallback), Option 8 (Output Speed comparison & ranking), Option 9 (Custom Model input with interactive menu rerouting on error), and Option 10 (Smart Task-Sized Optimizer).
   - Add `verify_dp141.py` asserting all 10 options and Option 9 error reroute hooks exist and `verify_routing_cooldowns.py` exits `0`.
4. **DP-032b (`cli.py` Behavioral Test for Startup Menu Options 6–10)**:
   - Add `verify_dp142.py` verifying deterministic dispatch for Options 6, 7, 8, 9, and 10 and running `verify_routing_cooldowns.py` exit `0`.
5. **DP-033a (`sources.py` URL SSRF Guard & Path Traversal Protection)**:
   - Harden `broutegpt_core/sources.py` to validate URL schemes (`http`/`https` only), block loopback/private/link-local hosts (`localhost`, `127.0.0.1`, `0.0.0.0`, `169.254.169.254`, `10.*`, `192.168.*`, `172.16-31.*`), enforce safe path resolution, and redact secrets from ingestion error strings via `_redact_secrets()`.
   - Add `verify_dp143.py` asserting SSRF/scheme validation and `verify_routing_cooldowns.py` exit `0`.
6. **DP-033b (`sources.py` Behavioral Test for Multimodal & Safe Source Ingestion)**:
   - Add `verify_dp144.py` testing valid local file/folder ingestion, rejection of unsafe URLs (`file://`, `http://127.0.0.1`, `http://169.254.169.254`), and secret redaction on errors, plus `verify_routing_cooldowns.py` exit `0`.
7. **DP-034a (`exporters.py` Out-Dir Confinement, Atomic Writes & Export Receipts)**:
   - Harden `broutegpt_core/exporters.py` so artifact exports validate destination paths inside `out_dir` (blocking `..` traversal outside `out_dir`), write atomically via temp-file + `os.replace()`, and expose structured export receipt metadata (`path`, `format`, `bytes_written`, `sha256`).
   - Add `verify_dp145.py` asserting atomic write & path confinement logic and `verify_routing_cooldowns.py` exit `0`.
8. **DP-034b (`exporters.py` Behavioral Test for Export Confinement & Receipts)**:
   - Add `verify_dp146.py` testing valid `md`/`json`/`csv`/`code` exports, `sha256` receipt integrity, and rejection of path traversal outside `out_dir`, plus `verify_routing_cooldowns.py` exit `0`.
9. **DP-035a (`broutegpt_core/__init__.py` & `broutegpt.py` Re-Export Sync)**:
   - Update `broutegpt_core/__init__.py` and `broutegpt.py` to cleanly re-export all new `cli.py`, `sources.py`, and `exporters.py` helpers without breaking existing imports.
   - Add `verify_dp147.py` asserting backward-compatible imports and `verify_routing_cooldowns.py` exit `0`.
10. **DP-035b (Wave 1D Final Integration & Routing Invariant Gate)**:
    - Add `verify_dp148.py` running end-to-end Wave 1D integration checks across `config`, `cli`, `sources`, and `exporters` and asserting `verify_routing_cooldowns.py` exits `0`.

