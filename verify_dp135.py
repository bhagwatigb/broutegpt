import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from broutegpt_core.config import BroutegptRuntimeConfig, load_runtime_config


def test_imports_cleanly():
    assert BroutegptRuntimeConfig is not None
    assert load_runtime_config is not None


def test_defaults():
    cfg = load_runtime_config()
    assert isinstance(cfg, BroutegptRuntimeConfig)
    assert cfg.local_models_enabled is False
    assert cfg.max_cooldown_seconds == 20.0
    assert cfg.ollama_base_url == "http://localhost:11434"
    assert cfg.cache_file == ".free_models_cache.json"


def test_explicit_override():
    cfg = load_runtime_config(local_models_enabled=True)
    assert cfg.local_models_enabled is True
    assert cfg.max_cooldown_seconds == 20.0


def test_env_local_models_enabled():
    os.environ["BROUTEGPT_LOCAL_MODELS"] = "1"
    try:
        cfg = load_runtime_config()
        assert cfg.local_models_enabled is True
    finally:
        del os.environ["BROUTEGPT_LOCAL_MODELS"]


def test_env_ollama_base_url():
    os.environ["OLLAMA_BASE_URL"] = "http://custom:1234"
    try:
        cfg = load_runtime_config()
        assert cfg.ollama_base_url == "http://custom:1234"
    finally:
        del os.environ["OLLAMA_BASE_URL"]


def test_env_cache_file():
    os.environ["BROUTEGPT_CACHE_FILE"] = "/tmp/custom_cache.json"
    try:
        cfg = load_runtime_config()
        assert cfg.cache_file == "/tmp/custom_cache.json"
    finally:
        del os.environ["BROUTEGPT_CACHE_FILE"]


if __name__ == "__main__":
    test_imports_cleanly()
    test_defaults()
    test_explicit_override()
    test_env_local_models_enabled()
    test_env_ollama_base_url()
    test_env_cache_file()
    print("verify_dp135.py: all assertions passed")
    sys.exit(0)
