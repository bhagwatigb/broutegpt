import sys
from broutegpt_core.config import _redact_secrets, redact_dict

def test_redact_secrets():
    # URL query params
    res1 = _redact_secrets("https://api.example.com/v1?api_key=secret123&other=val")
    assert "api_key=REDACTED" in res1, f"Expected redacted query param, got {res1}"

    # Bearer tokens
    res2 = _redact_secrets("Authorization: Bearer secrettokenabc")
    assert "Authorization: Bearer REDACTED" in res2 or "Bearer REDACTED" in res2, f"Expected bearer redacted, got {res2}"

    # Headers (x-api-key)
    res3 = _redact_secrets("x-api-key: myapikeyval")
    assert "x-api-key: REDACTED" in res3 or "REDACTED" in res3, f"Expected x-api-key redacted, got {res3}"

    # Raw provider key prefixes
    res4 = _redact_secrets("Here is AIzaSyA123456789012345678901234567890123 and gsk_1234567890abcdef12345678")
    assert "AIzaREDACTED" in res4, f"Expected AIzaREDACTED, got {res4}"
    assert "gsk_REDACTED" in res4, f"Expected gsk_REDACTED, got {res4}"

    print("test_redact_secrets passed.")

def test_redact_dict():
    data = {
        "url": "https://api.example.com/v1?token=secrettoken",
        "headers": {
            "Authorization": "Bearer tokenxyz",
            "x-api-key": "myapikeyval"
        },
        "message": "Here is key AIzaSyA123456789012345678901234567890123",
        "normal": "hello world"
    }
    redacted = redact_dict(data)
    assert "token=REDACTED" in redacted["url"]
    assert "Bearer REDACTED" in redacted["headers"]["Authorization"]
    # Check that x-api-key value is redacted
    val = redacted["headers"]["x-api-key"]
    assert val == "REDACTED" or "REDACTED" in val
    assert "AIzaREDACTED" in redacted["message"]
    assert redacted["normal"] == "hello world"
    print("test_redact_dict passed.")

if __name__ == "__main__":
    test_redact_secrets()
    test_redact_dict()
    print("verify_dp133 assertions passed successfully.")
    sys.exit(0)
