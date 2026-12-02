from broutegpt_core.config import validate_provider_key, _is_valid_key

def test_is_valid_key():
    assert _is_valid_key("sk-12345") is True
    assert _is_valid_key("your_api_key") is False
    assert _is_valid_key("changeme") is False
    assert _is_valid_key("  ") is False
    assert _is_valid_key("") is False
    assert _is_valid_key("xxx") is False
    print("test_is_valid_key passed")

def test_validate_provider_key():
    # Test valid keys
    assert validate_provider_key("gemini", "AI-valid-key") is True
    assert validate_provider_key("groq", "gsk_validkey123") is True
    
    # Test invalid keys
    assert validate_provider_key("gemini", "your_key") is False
    assert validate_provider_key("groq", "wrong-prefix") is False
    assert validate_provider_key("unknown", "any-key") is False
    
    print("test_validate_provider_key passed")

if __name__ == "__main__":
    test_is_valid_key()
    test_validate_provider_key()
    print("All tests passed!")
