import json
from pathlib import Path


PLAN_PATH = Path(__file__).resolve().parent / ".broutegpt" / "dp_plan.json"

WAVE_1C_DPS = [
    {
        "id": 127,
        "title": "DP-025a: Audit broutegpt_core/config.py & broutegpt.py Re-Exports",
        "depends_on": [126],
        "description": (
            "Inspect broutegpt_core/config.py and broutegpt.py re-exports without modifying Python source files, "
            "and write config_audit_dp025.json documenting existing constants, functions, and re-export contracts."
        ),
        "deliverables": [
            "config_audit_dp025.json",
            "verify_dp127.py",
        ],
        "verification_criteria": (
            "verify_dp127.py asserts config_audit_dp025.json exists, is valid JSON, and lists all existing "
            "symbols in broutegpt_core/config.py and broutegpt.py."
        ),
        "status": "pending",
    },
    {
        "id": 128,
        "title": "DP-025b: Add Declarative PROVIDER_SPECS Registry to config.py",
        "depends_on": [127],
        "description": (
            "Add PROVIDER_SPECS metadata dictionary (env_var, display_name, base_url_env, default_base_url, "
            "key_prefixes, local) and get_provider_spec() helper in broutegpt_core/config.py while preserving "
            "PROVIDER_RATE_INFO and all existing exports."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp128.py",
        ],
        "verification_criteria": (
            "verify_dp128.py imports PROVIDER_SPECS, get_provider_spec, and PROVIDER_RATE_INFO from "
            "broutegpt_core.config and verifies all 6 providers cleanly."
        ),
        "status": "pending",
    },
    {
        "id": 129,
        "title": "DP-026a: Implement Layered .env Precedence Loader in config.py",
        "depends_on": [128],
        "description": (
            "Add load_layered_env() in broutegpt_core/config.py resolving explicit env_path, project .env, "
            "and ~/.broutegpt/.env in priority order without overriding pre-existing os.environ variables, "
            "and wire _load_env_file() to preserve backward compatibility."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp129.py",
        ],
        "verification_criteria": (
            "verify_dp129.py imports load_layered_env and _load_env_file from broutegpt_core.config cleanly."
        ),
        "status": "pending",
    },
    {
        "id": 130,
        "title": "DP-026b: Behavioral Test for Layered .env Precedence & Parsing",
        "depends_on": [129],
        "description": (
            "Write and run verify_dp130.py verifying os.environ precedence over .env files, project .env "
            "precedence over user-global ~/.broutegpt/.env, and quoted value parsing."
        ),
        "deliverables": [
            "verify_dp130.py",
        ],
        "verification_criteria": (
            "verify_dp130.py exits 0 testing layered .env precedence and quote stripping."
        ),
        "status": "pending",
    },
    {
        "id": 131,
        "title": "DP-027a: Add Per-Provider API Key Validation in config.py",
        "depends_on": [130],
        "description": (
            "Add validate_provider_key(provider, value) and enhance _is_valid_key() in broutegpt_core/config.py "
            "to reject empty strings, placeholder tokens (your_*, changeme, replace_me, xxx), and whitespace-corrupted keys."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp131.py",
        ],
        "verification_criteria": (
            "verify_dp131.py imports validate_provider_key and _is_valid_key from broutegpt_core.config cleanly."
        ),
        "status": "pending",
    },
    {
        "id": 132,
        "title": "DP-027b: Behavioral Test for Provider Key Validation & load_all_api_keys",
        "depends_on": [131],
        "description": (
            "Write and run verify_dp132.py testing valid and placeholder keys across Gemini, Groq, OpenRouter, "
            "NVIDIA, and Hugging Face and confirming load_all_api_keys() returns only valid keys."
        ),
        "deliverables": [
            "verify_dp132.py",
        ],
        "verification_criteria": (
            "verify_dp132.py exits 0 verifying key validation rules and load_all_api_keys()."
        ),
        "status": "pending",
    },
    {
        "id": 133,
        "title": "DP-028a: Harden Secret Redaction for Headers & Provider Key Tokens",
        "depends_on": [132],
        "description": (
            "Extend _redact_secrets() and add redact_dict() in broutegpt_core/config.py so URL query parameters, "
            "Bearer tokens, x-api-key headers, and raw provider key prefixes (AIza, gsk_, sk-or-v1-, nvapi-, hf_) "
            "are masked as REDACTED."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp133.py",
        ],
        "verification_criteria": (
            "verify_dp133.py imports _redact_secrets and redact_dict from broutegpt_core.config cleanly."
        ),
        "status": "pending",
    },
    {
        "id": 134,
        "title": "DP-028b: Behavioral Test for URL, Header & Token Secret Redaction",
        "depends_on": [133],
        "description": (
            "Write and run verify_dp134.py confirming raw API keys in query strings, Authorization headers, "
            "exception messages, and nested dicts are completely redacted."
        ),
        "deliverables": [
            "verify_dp134.py",
        ],
        "verification_criteria": (
            "verify_dp134.py exits 0 asserting zero secret leakage across all redaction cases."
        ),
        "status": "pending",
    },
    {
        "id": 135,
        "title": "DP-029a: Add Typed Runtime Config Snapshot in config.py",
        "depends_on": [134],
        "description": (
            "Add BroutegptRuntimeConfig dataclass and load_runtime_config() in broutegpt_core/config.py resolving "
            "local_models_enabled (default False unless BROUTEGPT_LOCAL_MODELS=1 or explicit override), "
            "max_cooldown_seconds=20.0, ollama_base_url, and cache_file."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp135.py",
        ],
        "verification_criteria": (
            "verify_dp135.py imports BroutegptRuntimeConfig and load_runtime_config from broutegpt_core.config cleanly."
        ),
        "status": "pending",
    },
    {
        "id": 136,
        "title": "DP-029b: Behavioral Test for Runtime Config & Local-Models Default Off",
        "depends_on": [135],
        "description": (
            "Write and run verify_dp136.py verifying local_models_enabled defaults to False, honors "
            "BROUTEGPT_LOCAL_MODELS=1 and explicit CLI overrides, and enforces max_cooldown_seconds == 20.0."
        ),
        "deliverables": [
            "verify_dp136.py",
        ],
        "verification_criteria": (
            "verify_dp136.py exits 0 verifying runtime config defaults and overrides."
        ),
        "status": "pending",
    },
    {
        "id": 137,
        "title": "DP-030a: Add Redacted Config Diagnostics Helper in config.py",
        "depends_on": [136],
        "description": (
            "Add get_config_diagnostics() in broutegpt_core/config.py returning configured providers, "
            "masked key previews, local_models_enabled status, and cache file metadata without leaking secrets."
        ),
        "deliverables": [
            "broutegpt_core/config.py",
            "verify_dp137.py",
        ],
        "verification_criteria": (
            "verify_dp137.py imports get_config_diagnostics from broutegpt_core.config and verifies no raw secrets appear."
        ),
        "status": "pending",
    },
    {
        "id": 138,
        "title": "DP-030b: Wave 1C Integration & Routing Invariant Gate",
        "depends_on": [137],
        "description": (
            "Write and run verify_dp138.py validating backward-compatible re-exports in broutegpt.py and running "
            "python3 verify_routing_cooldowns.py to confirm all three routing invariants pass with exit code 0."
        ),
        "deliverables": [
            "verify_dp138.py",
        ],
        "verification_criteria": (
            "verify_dp138.py exits 0 after confirming broutegpt.py imports and verify_routing_cooldowns.py pass."
        ),
        "status": "pending",
    },
]


def main() -> None:
    if not PLAN_PATH.exists():
        raise FileNotFoundError(f"Missing plan file: {PLAN_PATH}")

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    existing_dps = plan.get("dps", [])
    existing_ids = {int(dp["id"]) for dp in existing_dps}

    added = 0
    for dp in WAVE_1C_DPS:
        if int(dp["id"]) not in existing_ids:
            existing_dps.append(dp)
            added += 1

    plan["project_name"] = "broutegpt_stage1_wave1c_micro_dps"
    plan["overview"] = (
        "Stage 1 Wave 1C (DP-025 through DP-030) appended as 12 sequential, single-action micro-DPs "
        "(IDs 127..138) targeting broutegpt_core/config.py, each bounded to <=16 steps."
    )
    plan["dps"] = existing_dps

    PLAN_PATH.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    pending = [dp["id"] for dp in plan["dps"] if dp.get("status") != "verified"]
    print(f"Updated {PLAN_PATH}: added={added}, total_dps={len(plan['dps'])}, pending_ids={pending}")


if __name__ == "__main__":
    main()

