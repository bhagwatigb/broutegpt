#!/usr/bin/env python3
import unittest
import tempfile
import os
from pathlib import Path

from broutegpt_core.sources import (
    validate_source_url,
    _fetch_url_source,
    _load_sources_payload,
    resolve_safe_path,
)

class TestSourcesMultimodalAndSSRF(unittest.TestCase):
    def test_validate_source_url_valid(self):
        self.assertEqual(validate_source_url("http://example.com/api"), "http://example.com/api")
        self.assertEqual(validate_source_url("https://example.com/secure"), "https://example.com/secure")

    def test_validate_source_url_blocked_schemes(self):
        with self.assertRaises(ValueError) as ctx:
            validate_source_url("file:///etc/passwd")
        self.assertIn("not allowed", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_source_url("ftp://example.com/file")
        self.assertIn("not allowed", str(ctx.exception))

    def test_validate_source_url_ssrf_hosts(self):
        blocked_urls = [
            "http://localhost/admin",
            "http://127.0.0.1/metrics",
            "http://0.0.0.0/debug",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.1/internal",
            "http://192.168.1.1/router",
            "http://172.16.0.5/private",
        ]
        for url in blocked_urls:
            with self.assertRaises(ValueError) as ctx:
                validate_source_url(url)
            self.assertTrue(any(term in str(ctx.exception) for term in ["Loopback", "Link-local", "Private", "IP", "blocked"]))

    def test_fetch_url_source_redaction(self):
        # When fetching blocked or erroring URLs containing secrets, ensure they are redacted
        secret = "sk-or-v1-abcdef0123456789abcdef0123456789"
        res = _fetch_url_source(f"http://127.0.0.1/?key={secret}")
        self.assertNotIn(secret, res)
        self.assertIn("REDACTED", res)

    def test_load_sources_payload_local_file_and_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "alpha.txt").write_text("Hello from alpha source", encoding="utf-8")
            (d / "beta.md").write_text("# Heading beta", encoding="utf-8")

            # Test loading single file
            payload_file = _load_sources_payload(str(d / "alpha.txt"))
            self.assertEqual(payload_file["file_count"], 1)
            self.assertIn("alpha source", payload_file["full_text"])

            # Test loading directory recursively
            payload_dir = _load_sources_payload(str(d))
            self.assertEqual(payload_dir["file_count"], 2)
            self.assertIn("alpha.txt", payload_dir["summary"])
            self.assertIn("beta.md", payload_dir["summary"])
            self.assertIn("Hello from alpha source", payload_dir["full_text"])
            self.assertIn("Heading beta", payload_dir["full_text"])

    def test_resolve_safe_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir).resolve()
            sub = base / "sub"
            sub.mkdir()
            f = sub / "test.txt"
            f.write_text("safe content")

            resolved = resolve_safe_path("sub/test.txt", base_dir=base)
            self.assertEqual(resolved, f.resolve())

            # Test traversal attempt
            with self.assertRaises(ValueError):
                resolve_safe_path("../outside.txt", base_dir=base)

if __name__ == "__main__":
    unittest.main()
