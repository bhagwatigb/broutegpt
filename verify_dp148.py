#!/usr/bin/env python3
"""
verify_dp148.py - Wave 1D Final Integration & Routing Invariant Gate
Verifies end-to-end integration across broutegpt_core.config, cli, sources, exporters,
confirming verify_dp1.py, verify_dp2.py, and verify_dp3.py remain intact and exit 0,
and verify_routing_cooldowns.py exits 0.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

# Add workspace root to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from broutegpt_core.config import get_config_diagnostics, load_runtime_config
from broutegpt_core.cli import run_doctor, run_chatbot_cli
from broutegpt_core.sources import resolve_safe_path, validate_source_url
from broutegpt_core.exporters import _detect_output_format, _validate_out_dir_path


class TestWave1DIntegration(unittest.TestCase):
    def test_config_diagnostics(self):
        diag = get_config_diagnostics()
        self.assertIsInstance(diag, dict)
        self.assertIn("providers", diag)

    def test_sources_and_exporters_safety(self):
        # Test safe path resolution
        base = Path(os.getcwd())
        safe = resolve_safe_path("README.md", base)
        self.assertTrue(safe.exists())

        # Test URL validation
        val_url = validate_source_url("https://example.com")
        self.assertEqual(val_url, "https://example.com")

        # Test output format detection
        fmt = _detect_output_format("Write a python script", "auto")
        self.assertIn(fmt, ["code", "text", "markdown", "image", "html", "pdf", "docx"])

    def test_verify_scripts_intact(self):
        """Confirm verify_dp1.py, verify_dp2.py, verify_dp3.py (if present) run and exit 0."""
        for vscript in ["verify_dp1.py", "verify_dp2.py", "verify_dp3.py"]:
            if Path(vscript).exists():
                res = subprocess.run([sys.executable, vscript], capture_output=True, text=True)
                self.assertEqual(
                    res.returncode,
                    0,
                    f"{vscript} failed with exit code {res.returncode}:\n{res.stdout}\n{res.stderr}",
                )

    def test_routing_cooldowns_script(self):
        """Confirm verify_routing_cooldowns.py exists and exits 0."""
        self.assertTrue(Path("verify_routing_cooldowns.py").exists(), "verify_routing_cooldowns.py must exist")
        res = subprocess.run([sys.executable, "verify_routing_cooldowns.py"], capture_output=True, text=True)
        self.assertEqual(
            res.returncode,
            0,
            f"verify_routing_cooldowns.py failed:\n{res.stdout}\n{res.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
