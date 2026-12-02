import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from broutegpt_core.config import BroutegptRuntimeConfig, load_runtime_config


def test_imports_cleanly():
    assert BroutegptRuntimeConfig is not None
    assert load_runtime_config is not None


def test_default_local_models_disabled():
    cfg = load_runtime_config()
    assert isinstance(cfg, BroutegptRuntimeConfig)
    assert cfg.local_models_enabled is False


def test_max_cooldown_seconds_default():
    cfg = load_runtime_config()
    assert cfg.max_cooldown_seconds == 20.0


def test_env_local_models_enabled():
    os.environ["BROUTEGPT_LOCAL_MODELS"] = "1"
    try:
        cfg = load_runtime_config()
        assert cfg.local_models_enabled is True
    finally:
        del os.environ["BROUTEGPT_LOCAL_MODELS"]


def test_env_local_models_disabled_explicit_zero():
    os.environ["BROUTEGPT_LOCAL_MODELS"] = "0"
    try:
        cfg = load_runtime_config()
        assert cfg.local_models_enabled is False
    finally:
        del os.environ["BROUTEGPT_LOCAL_MODELS"]


def test_explicit_cli_override_true():
    cfg = load_runtime_config(local_models_enabled=True)
    assert cfg.local_models_enabled is True
    assert cfg.max_cooldown_seconds == 20.0


def test_explicit_cli_override_false_overrides_env():
    os.environ["BROUTEGPT_LOCAL_MODELS"] = "1"
    try:
        cfg = load_runtime_config(local_models_enabled=False)
        assert cfg.local_models_enabled is False
        assert cfg.max_cooldown_seconds == 20.0
    finally:
        del os.environ["BROUTEGPT_LOCAL_MODELS"]


def test_max_cooldown_seconds_always_twenty():
    cfg_default = load_runtime_config()
    cfg_env = load_runtime_config(local_models_enabled=True)
    cfg_env_false = load_runtime_config(local_models_enabled=False)
    assert cfg_default.max_cooldown_seconds == 20.0
    assert cfg_env.max_cooldown_seconds == 20.0
    assert cfg_env_false.max_cooldown_seconds == 20.0


if __name__ == "__main__":
    test_imports_cleanly()
    test_default_local_models_disabled()
    test_max_cooldown_seconds_default()
    test_env_local_models_enabled()
    test_env_local_models_disabled_explicit_zero()
    test_explicit_cli_override_true()
    test_explicit_cli_override_false_overrides_env()
    test_max_cooldown_seconds_always_twenty()
    print("verify_dp136.py: all assertions passed")
    sys.exit(0)
