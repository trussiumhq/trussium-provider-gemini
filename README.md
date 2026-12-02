# Trussium Gemini provider plugin

Standalone Python adapter for Google's Gemini API (`generateContent` / `streamGenerateContent`).
The application owner installs this package, supplies a Gemini API key through its
secret-management boundary, and explicitly registers `GeminiChatCapability`.

```python
from trussium.capabilities import CapabilityRegistry
from trussium_provider_gemini import GeminiChatCapability

registry = CapabilityRegistry()
registry.register("chat.completions", GeminiChatCapability(api_key="secret"))
registry.seal()
```

The adapter normalizes Gemini JSON and SSE responses, supports multimodal image
content parts and structured tool-call / tool-result round-tripping, maps bounded
HTTP failures, and does not log credentials or payloads. Dynamic loading remains
outside the package; follow Trussium ADR-0008.

Run offline tests with `uv run pytest`.
