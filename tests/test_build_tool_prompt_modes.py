import unittest

from broutegpt_agent.router_adapter import CloudFirstRouter, _compose_build_tool_system_prompt
from broutegpt_agent.tool_schemas import AGENT_TOOL_SPECS, to_openai_tools


class BuildToolPromptModeTests(unittest.TestCase):
    def test_native_mode_demands_exact_registered_function_names(self):
        prompt = _compose_build_tool_system_prompt(
            "BASE", native_tools_enabled=True, provider="groq", model_id="llama-3.3-70b-versatile"
        )
        self.assertIn("NATIVE FUNCTION-CALL MODE", prompt)
        self.assertIn("exact function name(s)", prompt)
        self.assertIn("Do not return a JSON action envelope", prompt)

    def test_gpt_oss_prompt_distinguishes_harmony_channel_from_tool_name(self):
        prompt = _compose_build_tool_system_prompt(
            "BASE", native_tools_enabled=True, provider="groq", model_id="openai/gpt-oss-120b"
        )
        self.assertIn("GPT-OSS / HARMONY", prompt)
        self.assertIn("commentary as the MESSAGE CHANNEL", prompt)
        self.assertIn("NEVER a function/tool name", prompt)

    def test_plain_retry_gets_json_action_contract(self):
        prompt = _compose_build_tool_system_prompt(
            "BASE", native_tools_enabled=False, provider="groq", model_id="openai/gpt-oss-120b"
        )
        self.assertIn("JSON ACTION MODE", prompt)
        self.assertIn("no native function tools", prompt.lower())
        self.assertIn("Do not attempt a function/tool call", prompt)

    def test_non_build_request_can_keep_original_system_prompt(self):
        class CapturingRouter:
            def __init__(self):
                self._cooldown_until = {}
                self._provider_cooldown_until = {}
                self.models_by_option = {}
                self.last_call_usage = {}
                self.seen_system_prompts = []

            def _call_model(self, provider, model_id, prompt, system_prompt, image_path, temperature, max_tokens, **kwargs):
                self.seen_system_prompts.append(system_prompt)
                return "ROUTER_OK"

        fake = CapturingRouter()
        adapter = CloudFirstRouter(router=fake)
        result = adapter._try_candidate_list(
            candidates=[{"provider": "groq", "id": "llama-3.3-70b-versatile", "chat": True}],
            prompt="hello", system_prompt="ORIGINAL SYSTEM", temperature=0.1, max_tokens=None,
            task_plan=None, history=None, validator=None, image_paths=None, stage_label="CHATBOT",
            native_tools=None,
        )
        self.assertEqual(result[0], "ROUTER_OK")
        self.assertEqual(fake.seen_system_prompts, ["ORIGINAL SYSTEM"])

    def test_http_400_native_tool_retry_switches_to_json_action_prompt(self):
        class FakeHTTP400(Exception):
            status_code = 400
            endpoint = "https://api.groq.com/openai/v1/chat/completions"
            request_id = "req_tool_validation"
            response_body = '{"error":{"code":"tool_use_failed"}}'

        class CapturingRouter:
            def __init__(self):
                self._cooldown_until = {}
                self.models_by_option = {}
                self.last_call_usage = {}
                self.calls = []

            def _call_model(self, provider, model_id, prompt, system_prompt, image_path, temperature, max_tokens, **kwargs):
                self.calls.append({"system_prompt": system_prompt, "native_tools": kwargs.get("native_tools")})
                if kwargs.get("native_tools") is not None:
                    raise FakeHTTP400("HTTP 400 tool validation failed")
                return '{"thought":"create file","action":"write_file","path":"hello.py","content":"print(\\"HELLO\\")"}'

        fake = CapturingRouter()
        adapter = CloudFirstRouter(router=fake)
        result = adapter._try_candidate_list(
            candidates=[{"provider": "groq", "id": "openai/gpt-oss-120b", "chat": True}],
            prompt="create hello.py", system_prompt="BASE BUILD PROMPT", temperature=0.1, max_tokens=None,
            task_plan=None, history=None, validator=None, image_paths=None, stage_label="CLOUD:deep",
            native_tools=[{"name": "write_file"}],
        )
        self.assertEqual(result[1], "groq:openai/gpt-oss-120b")
        self.assertEqual(len(fake.calls), 2)
        self.assertIsNotNone(fake.calls[0]["native_tools"])
        self.assertIn("GPT-OSS / HARMONY", fake.calls[0]["system_prompt"])
        self.assertIsNone(fake.calls[1]["native_tools"])
        self.assertIn("JSON ACTION MODE", fake.calls[1]["system_prompt"])

    def test_prompted_mcp_actions_are_registered_as_native_tools(self):
        names = {spec["name"] for spec in AGENT_TOOL_SPECS}
        self.assertIn("load_mcp_tool", names)
        self.assertIn("call_mcp_tool", names)
        openai_names = {item["function"]["name"] for item in to_openai_tools()}
        self.assertIn("load_mcp_tool", openai_names)
        self.assertIn("call_mcp_tool", openai_names)


if __name__ == "__main__":
    unittest.main()
