"""Regression tests for multi-provider autonomous-build routing.

All HTTP calls are mocked: these tests verify endpoint construction and
candidate preservation without consuming provider quota or requiring API keys.
"""

import os
import unittest
from unittest.mock import Mock, patch

from broutegpt_core.router import FreeLLMRouter
from broutegpt_agent.router_adapter import CloudFirstRouter


class ProviderEndpointTests(unittest.TestCase):
    def test_non_gemini_providers_use_plain_http_urls(self):
        cases = {
            "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
            "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
            "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY"),
            "huggingface": ("https://router.huggingface.co/v1/chat/completions", "HF_API_KEY"),
        }

        for provider, (expected_url, env_var) in cases.items():
            with self.subTest(provider=provider):
                response = Mock()
                response.json.return_value = {
                    "choices": [{"message": {"content": "provider-ok"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                }
                router = object.__new__(FreeLLMRouter)
                router.timeout = 5
                router.last_call_usage = {}

                with patch.dict(os.environ, {env_var: "unit-test-key"}, clear=False):
                    with patch("broutegpt_core.router.requests.post", return_value=response) as post:
                        result = router._call_model(
                            provider, "test-model", "test prompt", None, None, 0.0, 32
                        )

                self.assertEqual(result, "provider-ok")
                self.assertEqual(post.call_args.args[0], expected_url)
                self.assertTrue(expected_url.startswith("https://"))
                self.assertNotIn("[", post.call_args.args[0])
                self.assertNotIn("](", post.call_args.args[0])


class SourceEndpointSanityTests(unittest.TestCase):
    def test_provider_endpoint_sources_do_not_contain_markdown_url_wrappers(self):
        from pathlib import Path

        project_root = Path(__file__).resolve().parents[1]
        for relative in ("broutegpt_core/router.py", "broutegpt_core/exporters.py"):
            with self.subTest(source=relative):
                source = (project_root / relative).read_text(encoding="utf-8")
                self.assertNotRegex(source, r"\[https?://[^\]]+\]\(https?://")


class BuildCandidatePoolTests(unittest.TestCase):
    def test_deep_build_routing_keeps_all_cloud_providers_even_if_roles_favor_gemini(self):
        models_by_option = {
            "1": [{"provider": "ollama", "id": "local-coder", "chat": True}],
            "2": [{"provider": "gemini", "id": "gemini-2.5-pro", "chat": True, "input_limit": 100000, "output_limit": 8000, "est_tps": 50}],
            "3": [{"provider": "groq", "id": "llama-3.3-70b-versatile", "chat": True, "input_limit": 32000, "output_limit": 8000, "est_tps": 100}],
            "4": [{"provider": "openrouter", "id": "deepseek/deepseek-r1:free", "chat": True, "input_limit": 64000, "output_limit": 8000, "est_tps": 40}],
            "5": [
                {"provider": "nvidia", "id": "nvidia/nemotron-70b-instruct", "chat": True, "input_limit": 32000, "output_limit": 8000, "est_tps": 35},
                {"provider": "huggingface", "id": "meta-llama/Llama-3.1-70B-Instruct", "chat": True, "input_limit": 32000, "output_limit": 8000, "est_tps": 25},
            ],
        }
        # Simulate the reconfiguration drive selecting Gemini as the preferred
        # deep_synthesis role. It must not constrain the actual fallback pool.
        stub_router = type("RouterStub", (), {})()
        stub_router.models_by_option = models_by_option
        stub_router.role_config = {
            "deep_synthesis": [{"provider": "gemini", "id": "gemini-2.5-pro"}]
        }
        stub_router.selected_option = None
        stub_router.custom_model = None
        stub_router._cooldown_until = {}

        adapter = CloudFirstRouter(router=stub_router)
        expected_cloud_providers = {"gemini", "groq", "openrouter", "nvidia", "huggingface"}

        # The builder uses deep for architecture/build steps and speed for
        # subsequent implementation/debugging steps. max_context is its
        # final escalation path after repeated failures. All must preserve the
        # complete cloud pool regardless of the Gemini-only role preference.
        for tier in ("deep", "speed", "max_context"):
            with self.subTest(tier=tier):
                candidates, _ = adapter.get_cloud_candidates(
                    prompt="Build a multi-module software project", tier=tier
                )
                providers = {candidate["provider"] for candidate in candidates}
                self.assertEqual(providers, expected_cloud_providers)
                self.assertNotIn("ollama", providers)


if __name__ == "__main__":
    unittest.main()
