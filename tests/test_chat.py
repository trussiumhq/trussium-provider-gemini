"""Offline contract tests for the Gemini provider plugin."""

import asyncio
import json
from typing import Any

import httpx
from trussium.capabilities.chat import (
    ChatCompletionRequest,
    ChatMessage,
    ChatRole,
    ChatStreamDeltaEvent,
    ChatStreamEndEvent,
    ChatStreamErrorEvent,
    ChatStreamEvent,
    ChatStreamStartEvent,
    ChatToolCall,
    ChatToolDefinition,
    FinishReason,
)

from trussium_provider_gemini import GeminiChatCapability


def test_complete_normalizes_text_response() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["x-goog-api-key"] == "secret"
        return httpx.Response(
            200,
            json={
                "responseId": "resp-1",
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Hello from Gemini."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 9,
                },
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://generativelanguage.googleapis.com",
    )
    capability = GeminiChatCapability("secret", client=client)
    request = ChatCompletionRequest(
        model="gemini-2.5-pro",
        messages=[
            ChatMessage(role=ChatRole.SYSTEM, content="Be concise."),
            ChatMessage(role=ChatRole.USER, content="Hi"),
        ],
    )

    response = asyncio.run(capability.complete(request))

    assert response.provider == "gemini"
    assert response.choices[0].message.content == "Hello from Gemini."
    assert response.choices[0].finish_reason is FinishReason.STOP
    assert response.usage.total_tokens == 9


def test_complete_translates_multimodal_and_tool_round_trip() -> None:
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "responseId": "resp-tool",
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "id": "call_1",
                                            "name": "screenshot",
                                            "args": {"full_page": True},
                                        }
                                    }
                                ],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 4,
                        "totalTokenCount": 14,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "responseId": "resp-final",
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "I see a terminal."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 26,
                },
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://generativelanguage.googleapis.com",
    )
    capability = GeminiChatCapability("secret", client=client)

    first_req = ChatCompletionRequest.model_validate(
        {
            "model": "gemini-2.5-pro",
            "tools": [
                ChatToolDefinition(
                    name="screenshot",
                    description="Take a screenshot.",
                    parameters={"type": "object", "properties": {"full_page": {"type": "boolean"}}},
                )
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this screen."},
                        {"type": "image", "data": "aGVsbG8=", "media_type": "image/png"},
                        {"type": "image", "url": "https://example.com/screen.png"},
                    ],
                }
            ],
        }
    )
    first_res = asyncio.run(capability.complete(first_req))

    assert first_res.choices[0].finish_reason is FinishReason.TOOL_CALL
    assert first_res.choices[0].message.tool_calls == [
        ChatToolCall(id="call_1", name="screenshot", arguments={"full_page": True})
    ]
    assert captured[0]["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "screenshot",
                    "parameters": {
                        "type": "object",
                        "properties": {"full_page": {"type": "boolean"}},
                    },
                    "description": "Take a screenshot.",
                }
            ]
        }
    ]
    assert captured[0]["contents"][0]["parts"] == [
        {"text": "Inspect this screen."},
        {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}},
        {"fileData": {"fileUri": "https://example.com/screen.png"}},
    ]

    second_req = ChatCompletionRequest(
        model="gemini-2.5-pro",
        messages=[
            *first_req.messages,
            first_res.choices[0].message,
            ChatMessage(role=ChatRole.TOOL, tool_call_id="call_1", content="ok"),
        ],
    )
    second_res = asyncio.run(capability.complete(second_req))

    assert second_res.choices[0].message.content == "I see a terminal."
    assert captured[1]["contents"][-1] == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "screenshot", "response": {"result": "ok"}}}],
    }


def test_stream_normalizes_sse_lifecycle() -> None:
    sse = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"world"}]},"finishReason":"STOP"}],'
        b'"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5}}\n\n'
    )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=sse)),
        base_url="https://generativelanguage.googleapis.com",
    )
    capability = GeminiChatCapability("secret", client=client)
    req = ChatCompletionRequest(
        model="gemini-2.5-pro",
        messages=[ChatMessage(role=ChatRole.USER, content="Hi")],
        stream=True,
    )

    async def collect() -> list[ChatStreamEvent]:
        return [event async for event in capability.stream(req)]

    events = asyncio.run(collect())
    assert isinstance(events[0], ChatStreamStartEvent)
    assert isinstance(events[1], ChatStreamDeltaEvent)
    assert events[1].content == "Hello "
    assert isinstance(events[2], ChatStreamDeltaEvent)
    assert events[2].content == "world"
    assert isinstance(events[3], ChatStreamEndEvent)
    assert events[3].finish_reason is FinishReason.STOP


def test_http_errors_are_bounded() -> None:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(429, text="quota")),
        base_url="https://generativelanguage.googleapis.com",
    )
    capability = GeminiChatCapability("secret", client=client)
    req = ChatCompletionRequest(
        model="gemini-2.5-pro",
        messages=[ChatMessage(role=ChatRole.USER, content="Hi")],
        stream=True,
    )

    async def collect() -> list[ChatStreamEvent]:
        return [event async for event in capability.stream(req)]

    events = asyncio.run(collect())
    assert isinstance(events[0], ChatStreamErrorEvent)
    assert events[0].code == "gemini_rate_limited"


def test_gemini_strips_additional_properties_from_tool_schemas() -> None:
    from trussium.capabilities.chat import ChatToolDefinition

    req = ChatCompletionRequest(
        model="gemini-2.5-flash",
        messages=[ChatMessage(role=ChatRole.USER, content="Hi")],
        tools=[
            ChatToolDefinition(
                name="run_command",
                description="Run",
                parameters={
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"command": {"type": "string"}},
                },
            )
        ],
    )
    payload = GeminiChatCapability._payload(req)
    params = payload["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "additionalProperties" not in params
    assert "$schema" not in params
    assert params["properties"]["command"] == {"type": "string"}


def test_gemini_includes_thought_signature_on_function_calls() -> None:
    from trussium.capabilities.chat import ChatToolCall

    req = ChatCompletionRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            ChatMessage(
                role=ChatRole.ASSISTANT,
                tool_calls=[
                    ChatToolCall(
                        id="c1", name="browser_navigate", arguments={"url": "https://example.com"}
                    )
                ],
            )
        ],
    )
    payload = GeminiChatCapability._payload(req)
    part = payload["contents"][0]["parts"][0]
    assert part["functionCall"]["name"] == "browser_navigate"
    assert part["thoughtSignature"] == "skip_thought_signature_validator"
