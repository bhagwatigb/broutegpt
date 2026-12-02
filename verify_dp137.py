import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from broutegpt_core.config import get_config_diagnostics, load_runtime_config, PROVIDER_SPECS


def test_imports_cleanly():
    assert get_config_diagnostics is not None


def test_diagnostics_returns_dict():
    diag = get_config_diagnostics()
    assert isinstance(diag, dict)


def test_diagnostics_has_required_keys():
    diag = get_config_diagnostics()
    required_keys = [
        "providers",
        "local_models_enabled",
        "max_cooldown_seconds",
        "ollama_base_url",
        "cache_file",
        "cache_file_exists",
        "cache_file_size",
    ]
    for key in required_keys:
        assert key in diag, f"Missing key: {key}"


def test_providers_list_structure():
    diag = get_config_diagnostics()
    providers = diag["providers"]
    assert isinstance(providers, list)
    assert len(providers) == len(PROVIDER_SPECS)
    for p in providers:
        assert "name" in p
        assert "display_name" in p
        assert "configured" in p
        assert "key_preview" in p
        assert "local" in p


def test_no_secrets_leak():
    # Set a dummy secret in environment
    os.environ["GEMINI_API_KEY"] = "AIzaSySecretApiKey1234567890abcdef"
    os.environ["GROQ_API_KEY"] = "gsk_SecretGroqKey1234567890abcdef"

    diag = get_config_diagnostics()
    
    # Convert diagnostics to string representation and verify raw secrets don't appear
    diag_str = str(diag)
    assert "AIzaSySecretApiKey1234567890abcdef" not in diag_str
    assert "gsk_SecretGroqKey1234567890abcdef" not in diag_str

    # Check key previews are masked or formatted safely
    for p in diag["providers"]:
        if p["name"] == "gemini":
            assert p["configured"] is True
            assert "REDACTED" in p["key_preview"] or p["key_preview"] == "Not Configured" or "*" in p["key_preview"]
        elif p["name"] == "groq":
            assert p["configured"] is True


if __name__ == "__main__":
    test_imports_cleanly()
    test_diagnostics_returns_dict()
    test_diagnostics_has_required_keys()
    test_providers_list_structure()
    test_no_secrets_leak()
    print("verify_dp137.py: all assertions passed")
    sys.exit(0)
