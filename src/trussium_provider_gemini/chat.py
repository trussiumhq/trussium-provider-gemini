"""Google Gemini API chat adapter."""

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from trussium.capabilities.chat import (
    ChatCapability,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatContentPart,
    ChatImageContentPart,
    ChatMessage,
    ChatRole,
    ChatStreamDeltaEvent,
    ChatStreamEndEvent,
    ChatStreamErrorEvent,
    ChatStreamEvent,
    ChatStreamStartEvent,
    ChatTextContentPart,
    ChatToolCall,
    FinishReason,
    TokenUsage,
)
from trussium.errors import ProviderError


class GeminiProviderError(ProviderError):
    """Raised when a Gemini response cannot be normalized."""


class GeminiChatCapability(ChatCapability):
    """Normalize Google's Gemini API into Trussium chat contracts."""

    provider_name = "gemini"
    provider_display_name = "Gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://generativelanguage.googleapis.com",
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(base_url=self._base_url, timeout=timeout)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        try:
            response = await self._client.post(
                f"/v1beta/models/{request.model}:generateContent",
                headers=self._headers(),
                json=self._payload(request),
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise self._http_error(error.response.status_code) from error
        except httpx.HTTPError as error:
            raise GeminiProviderError(
                "Gemini request failed",
                code="gemini_connection_error",
            ) from error
        return self._normalize_response(request.model, response.json())

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[ChatStreamEvent]:
        stream_id = f"gemini-{request.model}"
        started = False
        try:
            async with self._client.stream(
                "POST",
                f"/v1beta/models/{request.model}:streamGenerateContent?alt=sse",
                headers=self._headers(),
                json=self._payload(request),
            ) as response:
                if response.status_code >= 400:
                    error = self._http_error(response.status_code)
                    yield ChatStreamErrorEvent(id=stream_id, code=error.code, message=error.message)
                    return

                yield ChatStreamStartEvent(
                    id=stream_id,
                    provider=self.provider_name,
                    model=request.model,
                )
                started = True

                last_finish = FinishReason.STOP
                last_usage = TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line.removeprefix("data: ").strip()
                    if not raw or raw == "[DONE]":
                        continue
                    chunk = json.loads(raw)
                    text, tool_calls, finish_reason = self._extract_candidate(chunk)
                    if text:
                        yield ChatStreamDeltaEvent(id=stream_id, content=text)
                    if finish_reason is not None:
                        last_finish = finish_reason
                    if tool_calls:
                        last_finish = FinishReason.TOOL_CALL
                    if "usageMetadata" in chunk:
                        last_usage = self._usage(chunk["usageMetadata"])

                yield ChatStreamEndEvent(
                    id=stream_id,
                    finish_reason=last_finish,
                    usage=last_usage,
                )
        except httpx.HTTPError:
            yield ChatStreamErrorEvent(
                id=stream_id if started else None,
                code="gemini_connection_error",
                message="Gemini stream failed",
            )

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "content-type": "application/json",
        }

    @classmethod
    def _payload(cls, request: ChatCompletionRequest) -> dict[str, Any]:
        system_texts = [
            cls._system_text(message)
            for message in request.messages
            if message.role == ChatRole.SYSTEM
        ]
        tool_names_by_id = cls._tool_names_by_id(request.messages)
        contents = [
            cls._message_to_content(message, tool_names_by_id)
            for message in request.messages
            if message.role != ChatRole.SYSTEM
        ]

        payload: dict[str, Any] = {"contents": contents}
        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}],
            }

        generation_config: dict[str, Any] = {}
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_output_tokens
        if generation_config:
            payload["generationConfig"] = generation_config

        if request.tools is not None:
            declarations: list[dict[str, Any]] = []
            for tool in request.tools:
                decl: dict[str, Any] = {
                    "name": tool.name,
                    "parameters": cls._sanitize_schema(tool.parameters),
                }
                if tool.description is not None:
                    decl["description"] = tool.description
                declarations.append(decl)
            payload["tools"] = [{"functionDeclarations": declarations}]

        return payload

    @classmethod
    def _sanitize_schema(cls, value: Any) -> Any:
        """Remove JSON Schema keywords rejected by Gemini function declarations."""
        if isinstance(value, Mapping):
            return {
                k: cls._sanitize_schema(v)
                for k, v in value.items()
                if k not in {"additionalProperties", "$schema"}
            }
        if isinstance(value, list):
            return [cls._sanitize_schema(item) for item in value]
        return value

    @staticmethod
    def _tool_names_by_id(messages: list[ChatMessage]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for message in messages:
            if message.tool_calls:
                for call in message.tool_calls:
                    mapping[call.id] = call.name
        return mapping

    @staticmethod
    def _system_text(message: ChatMessage) -> str:
        if isinstance(message.content, str):
            return message.content
        if message.content is None:
            return ""
        parts: list[str] = []
        for part in message.content:
            if not isinstance(part, ChatTextContentPart):
                raise GeminiProviderError(
                    "Gemini system messages support text content only",
                    code="gemini_invalid_system_content",
                )
            parts.append(part.text)
        return "\n".join(parts)

    @classmethod
    def _message_to_content(
        cls,
        message: ChatMessage,
        tool_names_by_id: Mapping[str, str],
    ) -> dict[str, Any]:
        if message.role == ChatRole.TOOL:
            assert message.tool_call_id is not None
            tool_name = tool_names_by_id.get(message.tool_call_id, message.tool_call_id)
            parts: list[dict[str, Any]] = []
            if isinstance(message.content, str):
                parts.append(
                    {
                        "functionResponse": {
                            "name": tool_name,
                            "response": {"result": message.content},
                        }
                    }
                )
            elif message.content is not None:
                text_parts = [p.text for p in message.content if isinstance(p, ChatTextContentPart)]
                parts.append(
                    {
                        "functionResponse": {
                            "name": tool_name,
                            "response": {"result": "\n".join(text_parts)},
                        }
                    }
                )
                for p in message.content:
                    if isinstance(p, ChatImageContentPart):
                        parts.append(cls._image_part(p))
            return {"role": "user", "parts": parts}

        role = "model" if message.role == ChatRole.ASSISTANT else "user"
        msg_parts: list[dict[str, Any]] = []
        if isinstance(message.content, str):
            msg_parts.append({"text": message.content})
        elif message.content is not None:
            msg_parts.extend(cls._content_part(part) for part in message.content)

        if message.tool_calls:
            for call in message.tool_calls:
                msg_parts.append(
                    {
                        "functionCall": {
                            "name": call.name,
                            "args": call.arguments,
                        },
                        "thoughtSignature": "skip_thought_signature_validator",
                    }
                )

        return {"role": role, "parts": msg_parts}

    @classmethod
    def _content_part(cls, part: ChatContentPart) -> dict[str, Any]:
        if isinstance(part, ChatTextContentPart):
            return {"text": part.text}
        if isinstance(part, ChatImageContentPart):
            return cls._image_part(part)
        raise GeminiProviderError(
            f"Unsupported chat content part: {type(part).__name__}",
            code="gemini_unsupported_content",
        )

    @staticmethod
    def _image_part(part: ChatImageContentPart) -> dict[str, Any]:
        if part.data is not None:
            return {
                "inlineData": {
                    "mimeType": part.media_type,
                    "data": part.data,
                }
            }
        return {
            "fileData": {
                "fileUri": part.url,
            }
        }

    def _normalize_response(
        self,
        model: str,
        payload: Mapping[str, Any],
    ) -> ChatCompletionResponse:
        try:
            text, tool_calls, finish_reason = self._extract_candidate(payload)
            if not text and not tool_calls:
                raise ValueError("missing text or tool_calls")
            resolved_finish = (
                FinishReason.TOOL_CALL if tool_calls else (finish_reason or FinishReason.STOP)
            )
            return ChatCompletionResponse(
                id=str(payload.get("responseId") or f"gemini-{model}"),
                provider=self.provider_name,
                model=str(payload.get("modelVersion") or model),
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(
                            role=ChatRole.ASSISTANT,
                            content=text or None,
                            tool_calls=tool_calls or None,
                        ),
                        finish_reason=resolved_finish,
                    )
                ],
                usage=self._usage(payload.get("usageMetadata")),
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise GeminiProviderError(
                "Gemini returned an invalid chat response",
                code="gemini_invalid_response",
            ) from error

    @classmethod
    def _extract_candidate(
        cls,
        payload: Mapping[str, Any],
    ) -> tuple[str, list[ChatToolCall], FinishReason | None]:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return "", [], None
        candidate = candidates[0]
        content = candidate.get("content", {})
        raw_parts = content.get("parts", [])

        texts: list[str] = []
        tool_calls: list[ChatToolCall] = []
        for idx, part in enumerate(raw_parts):
            if "text" in part:
                texts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"]
                args = fc.get("args", {})
                tool_calls.append(
                    ChatToolCall(
                        id=str(fc.get("id") or f"gemini-call-{idx}"),
                        name=str(fc["name"]),
                        arguments=dict(args) if isinstance(args, Mapping) else {},
                    )
                )

        raw_finish = candidate.get("finishReason")
        finish = cls._finish_reason(str(raw_finish)) if raw_finish is not None else None
        return "".join(texts), tool_calls, finish

    @staticmethod
    def _usage(value: Any) -> TokenUsage:
        usage = value if isinstance(value, Mapping) else {}
        input_tokens = int(usage.get("promptTokenCount", 0))
        output_tokens = int(usage.get("candidatesTokenCount", 0))
        total_tokens = int(usage.get("totalTokenCount", input_tokens + output_tokens))
        if total_tokens > input_tokens + output_tokens:
            output_tokens = total_tokens - input_tokens
        else:
            total_tokens = input_tokens + output_tokens
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _finish_reason(value: str) -> FinishReason:
        return {
            "STOP": FinishReason.STOP,
            "MAX_TOKENS": FinishReason.LENGTH,
            "SAFETY": FinishReason.CONTENT_FILTER,
            "RECITATION": FinishReason.CONTENT_FILTER,
        }.get(value, FinishReason.STOP)

    @staticmethod
    def _http_error(status_code: int) -> GeminiProviderError:
        if status_code == 429:
            return GeminiProviderError("Gemini rate limit exceeded", code="gemini_rate_limited")
        if status_code in {401, 403}:
            return GeminiProviderError(
                "Gemini authentication failed",
                code="gemini_authentication_failed",
            )
        return GeminiProviderError("Gemini request failed", code=f"gemini_http_{status_code}")
