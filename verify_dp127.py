import json
import os

def test_config_audit_exists():
    assert os.path.exists("config_audit_dp025.json"), "config_audit_dp025.json must exist."
    with open("config_audit_dp025.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict), "Audit data must be a JSON dictionary."
    assert data.get("dp_id") == "DP-025a", "dp_id must be DP-025a."
    assert "broutegpt_core/config.py" in data.get("audited_files", []), "config.py must be audited."
    assert "broutegpt.py" in data.get("audited_files", []), "broutegpt.py must be audited."

    config_info = data.get("config_py", {})
    constants = [c["name"] for c in config_info.get("constants", [])]
    assert "DEFAULT_CACHE_FILE" in constants
    assert "PROVIDER_RATE_INFO" in constants

    functions = [f["name"] for f in config_info.get("functions", [])]
    assert "_redact_secrets" in functions
    assert "_load_env_file" in functions
    assert "_is_valid_key" in functions
    assert "get_or_prompt_api_key" in functions
    assert "load_all_api_keys" in functions

    broutegpt_info = data.get("broutegpt_py", {})
    re_exports = broutegpt_info.get("re_exports", {})
    assert any("main" in symbols for symbols in re_exports.values())
    assert any("FreeLLMRouter" in symbols for symbols in re_exports.values())
    print("verify_dp127.py: All assertions passed successfully!")

if __name__ == "__main__":
    test_config_audit_exists()
