# BrouteGPT provider-routing diagnostics

This patch adds opt-in request/response diagnostics for both chatbot and `--build` API calls. It does not change provider endpoints, model ranking, prompt payloads, or fallback order.

## 1. Back up before applying

From Terminal:

```bash
cd ~/broutegpt
cp broutegpt_core/router.py broutegpt_core/router.py.before-provider-debug
cp broutegpt_agent/router_adapter.py broutegpt_agent/router_adapter.py.before-provider-debug
```

Apply only the two modified Python modules from this patch, then add the `tools/` and `tests/` files. Do not replace the whole repository with this diagnostic bundle if your local version has additional changes.

## 2. Run from the same working directory

The chatbot and build paths resolve `.env` and `.free_models_cache.json` differently when launched from a different current directory. Run both tests from the repository root to control for that:

```bash
cd ~/broutegpt
```

The diagnostic log does not record API keys, authorization headers, or prompt bodies. It records the resolved `.env` and model-cache paths, which provider keys are present (names only), provider/model inventory, endpoint, HTTP status, request ID, bounded error response body, prompt/system/history lengths and roles, `max_tokens`, temperature, and whether native tools were attached. When a build validator rejects a successful response, it records the validator reason and a bounded output preview.

## 3. Capture a chatbot baseline

```bash
BROUTEGPT_ROUTING_DEBUG=1 \
BROUTEGPT_DIAGNOSTIC_MODE=chatbot \
BROUTEGPT_ROUTING_LOG="$HOME/broutegpt/chatbot_provider_debug.jsonl" \
python3 ~/broutegpt/broutegpt.py --option deep --prompt "Reply with exactly: ROUTER_OK" --print
```

This uses the chatbot's normal router path with a short prompt and the deep-role candidate strategy, which is closer to the build planner's candidate ranking. If your normal chatbot pipeline is option 8 or another selection, repeat the baseline with that option as well.

## 4. Capture a minimal build run

Use a fresh temporary project directory. `--max-dps 1 --max-steps 1` keeps the test small while exercising the initial planner request and the first agent step if planning succeeds.

```bash
BROUTEGPT_ROUTING_DEBUG=1 \
BROUTEGPT_DIAGNOSTIC_MODE=build \
BROUTEGPT_ROUTING_LOG="$HOME/broutegpt/build_provider_debug.jsonl" \
python3 ~/broutegpt/broutegpt.py \
  --build "Create a minimal Python project containing hello.py, which prints HELLO, and verify_dp1.py, which runs hello.py and asserts that its output is exactly HELLO. Keep the implementation minimal." \
  --max-dps 1 \
  --max-steps 1 \
  --project-dir "$HOME/broutegpt_provider_debug_project"
```

Diagnostic mode suppresses permanent deletion of a cached model following 400/402/404 responses, so one failed probe does not erase that model from the cache. In-memory cooldowns still apply during this run. This preservation applies only while `BROUTEGPT_ROUTING_DEBUG=1`.

## 5. Summarize and compare

```bash
python3 ~/broutegpt/tools/summarize_routing_debug.py "$HOME/broutegpt/chatbot_provider_debug.jsonl"
python3 ~/broutegpt/tools/summarize_routing_debug.py "$HOME/broutegpt/build_provider_debug.jsonl"
python3 ~/broutegpt/tools/compare_provider_debug.py \
  "$HOME/broutegpt/chatbot_provider_debug.jsonl" \
  "$HOME/broutegpt/build_provider_debug.jsonl"
```

The comparison will show whether the same provider/model behaves differently and whether the build request differs in `max_tokens`, system-prompt size, prompt size, history, or native-tool definitions.

## 6. What the results mean

- **HTTP 400:** inspect `response_body`. Often indicates an invalid request parameter, schema, unsupported tool format, token cap or model-specific constraint; do not assume the model is invalid.
- **HTTP 401/403:** authentication, permission, entitlement or key issue. The build router temporarily cools down the provider after these statuses.
- **HTTP 402:** billing/credit/quota policy for that endpoint.
- **HTTP 404:** endpoint or model identifier not found. Check the response body and endpoint before deciding the cached model is stale.
- **HTTP 408/429:** timeout or rate/quota limiting.
- **HTTP 5xx:** provider/upstream service error.
- **No HTTP status / transport error:** DNS, TLS, connection, timeout, or local networking failure.
- **HTTP 200 followed by `output_validation_failure`:** the API call worked; the generated output failed BrouteGPT's JSON/agent validator. This is not a provider API rejection.
- **Native-tool retry:** the first build step's tool-enabled request failed and BrouteGPT retried the same model without tool definitions.

Do not share `.env`, keys, or full prompt bodies. The JSONL logs are intended to be shareable after a quick scan, but review response bodies and generated output previews before sending them.

## 7. Disable diagnostics

Unset the environment variables or open a new Terminal window:

```bash
unset BROUTEGPT_ROUTING_DEBUG BROUTEGPT_DIAGNOSTIC_MODE BROUTEGPT_ROUTING_LOG
```
