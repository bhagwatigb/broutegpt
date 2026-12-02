import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from broutegpt_core.router import ProviderAPIError, _raise_for_provider_response
from broutegpt_agent.router_adapter import CloudFirstRouter


class ProviderErrorDiagnosticsTests(unittest.TestCase):
    def test_http_error_contains_status_body_and_request_id(self):
        response = SimpleNamespace(
            ok=False,
            status_code=404,
            reason="Not Found",
            text='{"error":{"message":"model does not exist"}}',
            headers={"x-request-id": "req_test_123"},
        )
        with self.assertRaises(ProviderAPIError) as ctx:
            _raise_for_provider_response(
                response,
                provider="openrouter",
                model_id="vendor/model:free",
                url="https://openrouter.ai/api/v1/chat/completions",
            )
        err = ctx.exception
        self.assertEqual(err.status_code, 404)
        self.assertEqual(err.request_id, "req_test_123")
        self.assertIn("model does not exist", err.response_body)
        self.assertIn("openrouter:vendor/model:free HTTP 404", str(err))

    def test_gemini_key_is_redacted_from_endpoint(self):
        response = SimpleNamespace(
            ok=False,
            status_code=403,
            reason="Forbidden",
            text='{"error":"permission denied"}',
            headers={},
        )
        with self.assertRaises(ProviderAPIError) as ctx:
            _raise_for_provider_response(
                response,
                provider="gemini",
                model_id="gemini-test",
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent?key=secret-value",
            )
        self.assertNotIn("secret-value", str(ctx.exception))
        self.assertIn("REDACTED", str(ctx.exception))

    def test_successful_response_does_not_raise(self):
        response = SimpleNamespace(ok=True, status_code=200, headers={}, text="ok")
        _raise_for_provider_response(response, "groq", "example-model", "https://api.groq.com")


class FakeRouter:
    def __init__(self, error):
        self._error = error
        self._cooldown_until = {}
        self.models_by_option = {"3": [{"provider": "groq", "id": "test-model"}]}
        self.last_call_usage = {}
        self.call_count = 0

    def _call_model(self, *args, **kwargs):
        self.call_count += 1
        raise self._error


class RouterAdapterDiagnosticTests(unittest.TestCase):
    def test_503_body_containing_404_does_not_get_misclassified(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "routing.jsonl"
            error = ProviderAPIError.__new__(ProviderAPIError)
            error.status_code = 503
            error.endpoint = "https://api.groq.com/openai/v1/chat/completions"
            error.request_id = "req_503"
            error.response_body = '{"message":"upstream returned stale 404 reference"}'
            Exception.__init__(error, str(error.response_body))
            fake_router = FakeRouter(error)
            adapter = CloudFirstRouter(router=fake_router)
            env = {
                "BROUTEGPT_ROUTING_DEBUG": "1",
                "BROUTEGPT_ROUTING_LOG": str(log_path),
            }
            with patch.dict(os.environ, env, clear=False):
                result = adapter._try_candidate_list(
                    candidates=[{"provider": "groq", "id": "test-model", "chat": True}],
                    prompt="test",
                    system_prompt=None,
                    temperature=0.1,
                    max_tokens=64,
                    task_plan=None,
                    history=None,
                    validator=None,
                    image_paths=None,
                    stage_label="TEST",
                )
            self.assertIsNone(result[0])
            self.assertNotIn(("groq", "test-model"), fake_router._cooldown_until)
            self.assertEqual(len(fake_router.models_by_option["3"]), 1)
            rows = [json.loads(x) for x in log_path.read_text().splitlines()]
            fallback = next(x for x in rows if x.get("event") == "fallback_decision")
            self.assertEqual(fallback.get("http_status"), 503)
            self.assertEqual(fallback.get("cooldown_action"), "none")

    def test_503_body_word_tool_does_not_trigger_plain_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "routing.jsonl"
            error = ProviderAPIError.__new__(ProviderAPIError)
            error.status_code = 503
            error.endpoint = "https://api.groq.com/openai/v1/chat/completions"
            error.request_id = "req_503_tool"
            error.response_body = '{"message":"tool service temporarily unavailable"}'
            Exception.__init__(error, str(error.response_body))
            fake_router = FakeRouter(error)
            adapter = CloudFirstRouter(router=fake_router)
            env = {
                "BROUTEGPT_ROUTING_DEBUG": "1",
                "BROUTEGPT_ROUTING_LOG": str(log_path),
            }
            with patch.dict(os.environ, env, clear=False):
                adapter._try_candidate_list(
                    candidates=[{"provider": "groq", "id": "test-model", "chat": True}],
                    prompt="test",
                    system_prompt=None,
                    temperature=0.1,
                    max_tokens=64,
                    task_plan=None,
                    history=None,
                    validator=None,
                    image_paths=None,
                    stage_label="TEST",
                    native_tools=[{"name": "test_tool"}],
                )
            self.assertEqual(fake_router.call_count, 1)

    def test_diagnostic_mode_does_not_delete_model_after_400(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "routing.jsonl"
            error = ProviderAPIError.__new__(ProviderAPIError)
            error.status_code = 400
            error.endpoint = "https://api.groq.com/openai/v1/chat/completions"
            error.request_id = "req_400"
            error.response_body = '{"message":"invalid request schema"}'
            Exception.__init__(error, "HTTP 400 invalid request schema")
            fake_router = FakeRouter(error)
            adapter = CloudFirstRouter(router=fake_router)
            env = {
                "BROUTEGPT_ROUTING_DEBUG": "1",
                "BROUTEGPT_ROUTING_LOG": str(log_path),
            }
            with patch.dict(os.environ, env, clear=False):
                adapter._try_candidate_list(
                    candidates=[{"provider": "groq", "id": "test-model", "chat": True}],
                    prompt="test",
                    system_prompt=None,
                    temperature=0.1,
                    max_tokens=64,
                    task_plan=None,
                    history=None,
                    validator=None,
                    image_paths=None,
                    stage_label="TEST",
                )
            self.assertEqual(len(fake_router.models_by_option["3"]), 1)
            rows = [json.loads(x) for x in log_path.read_text().splitlines()]
            self.assertTrue(any(x.get("event") == "cache_removal_suppressed" for x in rows))


if __name__ == "__main__":
    unittest.main()
