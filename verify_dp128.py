from broutegpt_core.config import PROVIDER_SPECS, get_provider_spec, PROVIDER_RATE_INFO

EXPECTED_PROVIDERS = {
    "ollama",
    "gemini",
    "groq",
    "openrouter",
    "nvidia",
    "huggingface",
}

REQUIRED_KEYS = {
    "env_var",
    "display_name",
    "base_url_env",
    "default_base_url",
    "key_prefixes",
    "local",
}


def main() -> None:
    # PROVIDER_SPECS contains exactly the 6 expected providers
    assert set(PROVIDER_SPECS.keys()) == EXPECTED_PROVIDERS, f"Provider keys mismatch: {set(PROVIDER_SPECS.keys())}"

    # PROVIDER_RATE_INFO still contains all 6 providers (preserved)
    assert set(PROVIDER_RATE_INFO.keys()) == EXPECTED_PROVIDERS, f"Rate info keys mismatch: {set(PROVIDER_RATE_INFO.keys())}"

    for provider in EXPECTED_PROVIDERS:
        spec = PROVIDER_SPECS[provider]
        assert isinstance(spec, dict), f"{provider} spec is not a dict"
        assert REQUIRED_KEYS.issubset(set(spec.keys())), f"{provider} missing keys: {REQUIRED_KEYS - set(spec.keys())}"
        assert isinstance(spec["env_var"], str) and spec["env_var"], f"{provider} env_var invalid"
        assert isinstance(spec["display_name"], str) and spec["display_name"], f"{provider} display_name invalid"
        assert isinstance(spec["base_url_env"], str) and spec["base_url_env"], f"{provider} base_url_env invalid"
        assert isinstance(spec["default_base_url"], str) and spec["default_base_url"], f"{provider} default_base_url invalid"
        assert isinstance(spec["key_prefixes"], list), f"{provider} key_prefixes not a list"
        assert isinstance(spec["local"], bool), f"{provider} local not a bool"

        # get_provider_spec returns the same spec (case-insensitive lookup)
        fetched = get_provider_spec(provider)
        assert fetched is spec, f"get_provider_spec('{provider}') did not return the spec object"
        fetched_upper = get_provider_spec(provider.upper())
        assert fetched_upper is spec, f"get_provider_spec('{provider.upper()}') did not return the spec object"

    # Unknown provider returns None
    assert get_provider_spec("nonexistent_provider") is None
    assert get_provider_spec("UNKNOWN") is None

    # Specific spot checks
    assert PROVIDER_SPECS["ollama"]["local"] is True
    assert PROVIDER_SPECS["ollama"]["default_base_url"] == "http://localhost:11434"
    assert PROVIDER_SPECS["gemini"]["local"] is False
    assert "gsk_" in PROVIDER_SPECS["groq"]["key_prefixes"]
    assert "sk-or-" in PROVIDER_SPECS["openrouter"]["key_prefixes"]
    assert "nvapi-" in PROVIDER_SPECS["nvidia"]["key_prefixes"]
    assert "hf_" in PROVIDER_SPECS["huggingface"]["key_prefixes"]

    print("verify_dp128: all 6 providers verified cleanly")


if __name__ == "__main__":
    main()
