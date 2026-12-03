#!/usr/bin/env python3
import sys
import unittest
from broutegpt_core.config import get_config_diagnostics
from broutegpt_core.cli import run_doctor

class TestDP1Minimal(unittest.TestCase):
    def test_config_diagnostics(self):
        diag = get_config_diagnostics()
        self.assertIsInstance(diag, dict)
        self.assertIn("providers", diag)
        self.assertIn("local_models_enabled", diag)
        self.assertIn("cache_file", diag)

    def test_doctor_output(self):
        # Just ensure run_doctor runs without error and returns dict
        report = run_doctor()
        self.assertIsInstance(report, dict)
        self.assertIn("status", report)

if __name__ == "__main__":
    unittest.main()
