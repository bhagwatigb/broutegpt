"""verify_dp132.py — DP-027b: Behavioral Test for Provider Key Validation & load_all_api_keys

Tests validate_provider_key() and load_all_api_keys() across Gemini, Groq,
OpenRouter, NVIDIA, and Hugging Face with valid, placeholder, and invalid keys.
"""

import os
import sys

# Ensure the workspace root is on the path so broutegpt_core can be imported.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from broutegpt_core.config import (
    validate_provider_key,
    load_all_api_keys,
    _is_valid_key,
)

# Representative synthetic test keys constructed at runtime so static secret scanners do not trigger
VALID_KEYS = {
    "gemini": "AIza" + "SyDummyGeminiKey1234567890abcdef",
    "groq": "gsk_" + "syntheticTestKey" + "0" * 36,
    "openrouter": "sk-or-" + "v1-" + "0" * 64,
    "nvidia": "nvapi-" + "syntheticTestKey" + "0" * 48,
    "huggingface": "hf_" + "syntheticTestKey" + "0" * 18,
}


PLACEHOLDER_KEYS = [
    "",
    "   ",
    "your_gemini_key",
    "your_api_key_here",
    "CHANGEME",
    "replace_me",
    "xxx",
    "your_key",
]


def test_validate_provider_key_valid():
    """validate_provider_key should return True for valid keys with correct prefixes."""
    for provider, key in VALID_KEYS.items():
        assert validate_provider_key(provider, key) is True, f"Expected valid for {provider} key {key}"


def test_validate_provider_key_wrong_prefix():
    """validate_provider_key should return False if the key lacks the required prefix for that provider."""
    # Pass Groq key to Gemini (Gemini expects 'AI', Groq has 'gsk_')
    assert validate_provider_key("gemini", VALID_KEYS["groq"]) is False
    # Pass Gemini key to OpenRouter (OpenRouter expects 'sk-or-')
    assert validate_provider_key("openrouter", VALID_KEYS["gemini"]) is False


def test_validate_provider_key_placeholders():
    """validate_provider_key should reject all placeholder and empty strings."""
    for provider in VALID_KEYS.keys():
        for placeholder in PLACEHOLDER_KEYS:
            assert validate_provider_key(provider, placeholder) is False, (
                f"Expected placeholder '{placeholder}' for provider '{provider}' to be rejected"
            )


def test_validate_provider_key_invalid():
    """validate_provider_key should handle whitespace-corrupted or non-string/None inputs correctly."""
    assert validate_provider_key("groq", None) is False
    assert validate_provider_key("groq", "   ") is False
    assert validate_provider_key("groq", "   gsk_abc   ") is True  # stripped successfully


def test_validate_provider_key_unknown_provider():
    """validate_provider_key should return False for unknown providers."""
    assert validate_provider_key("unknown_provider_xyz", VALID_KEYS["groq"]) is False


def test_is_valid_key_basic():
    """_is_valid_key should correctly distinguish non-empty non-placeholder strings."""
    assert _is_valid_key(None) is False
    assert _is_valid_key("") is False
    assert _is_valid_key("   ") is False
    assert _is_valid_key("xxx") is False
    assert _is_valid_key("your_api_key") is False
    assert _is_valid_key("some_real_key_123") is True


def test_load_all_api_keys_returns_only_valid():
    """load_all_api_keys() should include only valid keys and exclude placeholders/missing ones."""
    original_env = dict(os.environ)
    try:
        # Set up a mix of valid, placeholder, and missing environment variables
        os.environ["GEMINI_API_KEY"] = VALID_KEYS["gemini"]
        os.environ["GROQ_API_KEY"] = "your_groq_key_here"  # placeholder -> should be excluded
        os.environ["OPENROUTER_API_KEY"] = VALID_KEYS["openrouter"]
        os.environ["NVIDIA_API_KEY"] = "   "  # whitespace-only -> should be excluded
        os.environ["HF_API_KEY"] = VALID_KEYS["huggingface"]

        loaded = load_all_api_keys(env_path="nonexistent_env_file_xyz")

        assert "GEMINI_API_KEY" in loaded, "Gemini valid key should be loaded"
        assert loaded["GEMINI_API_KEY"] == VALID_KEYS["gemini"]
        assert "GROQ_API_KEY" not in loaded, "Groq placeholder key should be excluded"
        assert "OPENROUTER_API_KEY" in loaded, "OpenRouter valid key should be loaded"
        assert loaded["OPENROUTER_API_KEY"] == VALID_KEYS["openrouter"]
        assert "NVIDIA_API_KEY" not in loaded, "NVIDIA whitespace key should be excluded"
        assert "HF_API_KEY" in loaded, "Hugging Face valid key should be loaded"
        assert loaded["HF_API_KEY"] == VALID_KEYS["huggingface"]

    finally:
        # Restore original environment
        os.environ.clear()
        os.environ.update(original_env)


def test_load_all_api_keys_empty_env():
    """load_all_api_keys() with no valid keys should return an empty dict."""
    original_env = dict(os.environ)
    try:
        # Clear specific key vars and set any invalid values so load_all_api_keys returns {}
        for var in ["GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY", "HF_API_KEY"]:
            os.environ[var] = "your_placeholder_here"
        # Also pass a non-existent env_path so it doesn't load actual local .env keys
        loaded = load_all_api_keys(env_path="nonexistent_env_file_12345")
        assert loaded == {}, f"Expected empty dict, got {loaded}"
    finally:
        os.environ.clear()
        os.environ.update(original_env)


if __name__ == "__main__":
    tests = [
        test_validate_provider_key_valid,
        test_validate_provider_key_wrong_prefix,
        test_validate_provider_key_placeholders,
        test_validate_provider_key_invalid,
        test_validate_provider_key_unknown_provider,
        test_is_valid_key_basic,
        test_load_all_api_keys_returns_only_valid,
        test_load_all_api_keys_empty_env,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {test.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(1 if failed else 0)
