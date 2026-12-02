import json
import sys
from broutegpt_core.config import get_config_diagnostics
from broutegpt_core.cli import run_doctor

def test_diagnostics():
    diag = get_config_diagnostics()
    
    # Assert expected keys
    assert "providers" in diag
    assert "local_models_enabled" in diag
    assert "cache_file" in diag
    
    # Assert no raw secrets (check for common prefixes or long keys)
    for p in diag["providers"]:
        preview = p["key_preview"]
        assert "AIzaSy" not in preview
        assert not (len(preview) > 20 and not preview.startswith("...") and not "..." in preview)
        
    print("Diagnostics schema and redaction verified.")

if __name__ == "__main__":
    test_diagnostics()
    print("verify_dp139.py PASSED")
