# broutegpt provider-routing repair

## Root cause

The non-Gemini OpenAI-compatible provider URLs in `broutegpt_core/router.py` had been changed into Markdown link strings (`[URL](URL)`). `requests.post()` cannot use these as HTTP URLs and raises `No connection adapters were found`. The autonomous router responded by cooling down the affected provider, so Gemini appeared to be the only working cloud provider even though the catalog and candidate-selection code still contained Groq, OpenRouter, NVIDIA, and Hugging Face models.

The same malformed URL pattern appeared in `broutegpt_core/exporters.py` for image-generation providers and Pollinations fallbacks. Those URLs were restored to plain URLs as well.

## Changes

- Restored plain HTTPS URLs for Groq, OpenRouter, NVIDIA NIM, and Hugging Face chat completions.
- Restored plain URLs for the Hugging Face, OpenRouter, and Gemini image endpoints and both Pollinations fallback endpoints.
- Added deterministic unit tests that mock HTTP responses and verify all non-Gemini chat endpoints.
- Added a build-routing regression test confirming `deep`, `speed`, and `max_context` tiers retain Gemini, Groq, OpenRouter, NVIDIA, and Hugging Face candidates even when the role configuration prefers Gemini.

## Verify

Run from the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q broutegpt.py broutegpt_core broutegpt_agent tests
```

No provider API calls are made by these regression tests.
