#!/usr/bin/env python3
"""Behavioral verification for broutegpt_core.config (DP-035b support)."""
import sys
import unittest

from broutegpt_core.config import get_provider_spec, load_runtime_config


class TestConfigBehavioral(unittest.TestCase):
    def test_load_runtime_config_returns_object(self):
        cfg = load_runtime_config(local_models_enabled=False)
        self.assertIsNotNone(cfg)

    def test_get_provider_spec_ollama(self):
        spec = get_provider_spec("ollama")
        self.assertIsNotNone(spec)


if __name__ == "__main__":
    unittest.main()
