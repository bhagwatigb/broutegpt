import unittest
from pathlib import Path
from broutegpt_core.sources import validate_source_url, resolve_safe_path, _redact_secrets, _fetch_url_source

class TestDP143Sources(unittest.TestCase):
    def test_validate_source_url_schemes(self):
        self.assertEqual(validate_source_url("http://example.com"), "http://example.com")
        self.assertEqual(validate_source_url("https://example.com/path?query=1"), "https://example.com/path?query=1")
        with self.assertRaises(ValueError):
            validate_source_url("ftp://example.com")
        with self.assertRaises(ValueError):
            validate_source_url("file:///etc/passwd")

    def test_validate_source_url_ssrf(self):
        bad_urls = [
            "http://localhost/",
            "http://127.0.0.1/",
            "http://0.0.0.0/",
            "http://169.254.169.254/",
            "http://10.0.0.1/",
            "http://192.168.1.1/",
            "http://172.16.0.1/"
        ]
        for u in bad_urls:
            with self.assertRaises(ValueError):
                validate_source_url(u)
            print(f"PASS: Blocked SSRF URL: {u}")

    def test_resolve_safe_path(self):
        tmp = Path("/tmp")
        p = resolve_safe_path("foo.txt", base_dir=tmp)
        self.assertTrue(str(p).startswith(str(tmp.resolve(strict=False))))
        with self.assertRaises(ValueError):
            resolve_safe_path("../etc/passwd", base_dir=tmp)

    def test_redact_secrets_in_errors(self):
        msg = _redact_secrets("Failed with key sk-or-v1-abcdef0123456789abcdef0123456789")
        self.assertIn("REDACTED", msg)
        self.assertNotIn("sk-or-v1-abcdef0123456789abcdef0123456789", msg)

    def test_fetch_url_source_error_redaction(self):
        res = _fetch_url_source("http://localhost/secret-key=sk-or-v1-abcdef0123456789abcdef0123456789")
        self.assertIn("[Failed to fetch URL", res)
        self.assertIn("REDACTED", res)
        print("PASS: _fetch_url_source handled SSRF error and redacted secrets successfully.")

if __name__ == "__main__":
    unittest.main()
