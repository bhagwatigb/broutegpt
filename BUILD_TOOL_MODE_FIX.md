# BrouteGPT build tool-mode compatibility fix

> **Prerequisite:** This is an incremental patch for the diagnostic-enabled source state produced by `BrouteGPT_Provider_Routing_Diagnostics_Patch.zip`. Apply that diagnostics patch first (as in the user's current setup), then apply this patch.

## Why this patch exists

The diagnostic log showed the Groq `openai/gpt-oss-120b` build-step request returning HTTP 400 because Groq parsed a generated function call named `commentary`, which was not one of the ten supplied functions. The same model then returned HTTP 200 when BrouteGPT retried without native tools. This is not an API-key, endpoint, quota, 404, or 503 failure.

The source had an ambiguous contract: `STEP_SYSTEM_PROMPT` required a JSON action envelope while `CloudFirstRouter` also attached native function definitions. The patch makes the output contract explicit per request variant:

- Native-tool request: invoke exact functions supplied in the request; for GPT-OSS, explicitly distinguish the Harmony `commentary` channel from a function recipient/name.
- Plain retry or model without native-tool support: return the JSON action envelope.

It also registers `load_mcp_tool` and `call_mcp_tool` in `AGENT_TOOL_SPECS`, matching actions already documented and handled by the orchestrator.

## Files changed

- `broutegpt_agent/dp_orchestrator.py`
- `broutegpt_agent/router_adapter.py`
- `broutegpt_agent/tool_schemas.py`
- `tests/test_build_tool_prompt_modes.py`

## Safety / compatibility

- No provider endpoints, keys, model inventory, candidate ordering, or provider ranking are changed.
- Chatbot requests are not changed because the mode-specific prompt helper is applied only when `query_autonomous(..., use_native_tools=True)` supplied build tools.
- The existing HTTP 400 plain retry remains in place, but now receives an explicit JSON-action contract.
- Tool names still pass through BrouteGPT's action validators and permission checks before execution.

## Verification

Run:

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile broutegpt_agent/dp_orchestrator.py broutegpt_agent/router_adapter.py broutegpt_agent/tool_schemas.py
```

This patch has offline unit-test coverage. A live Groq API run is still required to verify that the GPT-OSS model now emits one of the registered function names rather than the invalid `commentary` function name.
