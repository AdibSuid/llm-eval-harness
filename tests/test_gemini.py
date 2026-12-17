"""Gemini generateContent adapter, exercised against canned HTTP responses (no network).

Response shapes follow Google's API reference (aistudio.google.com/api-reference/
generate-content, read 2026-12-17): candidates[].content.parts[].text, the `thought`
part flag, finishReason, promptFeedback.blockReason and usageMetadata.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from evalharness.providers.base import (
    ContentBlockedError,
    GenerationRequest,
    InvalidResponseError,
    PermanentProviderError,
    ProviderTimeoutError,
    RateLimitError,
    TransientProviderError,
)
from evalharness.providers.gemini import GeminiProvider

pytestmark = pytest.mark.anyio

KEY = "AIza-test-SECRET-key"
SCHEMA: dict[str, Any] = {"type": "object", "properties": {"title": {"type": "string"}}}


def ok_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "planning the answer...", "thought": True},
                        {"text": '{"title": '},
                        {"text": '"SOP"}'},
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 120,
            "candidatesTokenCount": 30,
            "thoughtsTokenCount": 250,
            "totalTokenCount": 400,
        },
        "modelVersion": "gemini-4-hydrogen",
    }
    body.update(overrides)
    return body


class Server:
    """Records requests and replies with a canned response."""

    def __init__(self, reply: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._reply = reply

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._reply(request)

    @property
    def body(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self.requests[-1].content)
        return parsed


def provider(server: Server, **kwargs: Any) -> GeminiProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return GeminiProvider(model="gemini-4-hydrogen", api_key=KEY, client=client, **kwargs)


def reply(status: int = 200, body: Any = None, headers: dict[str, str] | None = None) -> Server:
    payload = ok_body() if body is None and status == 200 else body
    return Server(lambda _r: httpx.Response(status, json=payload, headers=headers))


def req(**overrides: Any) -> GenerationRequest:
    fields: dict[str, Any] = {
        "system": "You extract checklists.",
        "user": "Doc text",
        "response_schema": SCHEMA,
    }
    fields.update(overrides)
    return GenerationRequest(**fields)


class TestRequestBuilding:
    async def test_posts_to_generate_content_with_key_in_header_not_url(self) -> None:
        server = reply()

        await provider(server).generate(req())

        sent = server.requests[0]
        assert sent.method == "POST"
        assert str(sent.url) == (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-4-hydrogen:generateContent"
        )
        assert sent.headers["x-goog-api-key"] == KEY
        assert KEY not in str(sent.url)

    async def test_json_schema_mode_sends_mime_type_and_schema(self) -> None:
        server = reply()

        await provider(server, schema_mode="json_schema").generate(req())

        assert server.body == {
            "systemInstruction": {"parts": [{"text": "You extract checklists."}]},
            "contents": [{"role": "user", "parts": [{"text": "Doc text"}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": SCHEMA,
            },
        }

    async def test_json_mode_sends_mime_type_only(self) -> None:
        server = reply()

        await provider(server, schema_mode="json").generate(req())

        assert server.body["generationConfig"] == {"responseMimeType": "application/json"}

    async def test_none_mode_sends_neither(self) -> None:
        server = reply()

        await provider(server, schema_mode="none").generate(req())

        assert "generationConfig" not in server.body

    async def test_optional_generation_settings_are_forwarded(self) -> None:
        server = reply()

        await provider(server, thinking_level="low").generate(
            req(temperature=0.0, max_output_tokens=2048, seed=7)
        )

        config = server.body["generationConfig"]
        assert config["temperature"] == 0.0
        assert config["maxOutputTokens"] == 2048
        assert config["seed"] == 7
        assert config["thinkingConfig"] == {"thinkingLevel": "LOW"}

    async def test_empty_system_prompt_is_omitted(self) -> None:
        server = reply()

        await provider(server).generate(req(system=""))

        assert "systemInstruction" not in server.body

    async def test_metadata_is_never_sent(self) -> None:
        server = reply()

        await provider(server).generate(req(metadata={"case_id": "pdf-checklist-001"}))

        assert b"pdf-checklist-001" not in server.requests[0].content


class TestResponseParsing:
    async def test_joins_text_parts_and_skips_thoughts(self) -> None:
        response = await provider(reply()).generate(req())

        assert response.text == '{"title": "SOP"}'
        assert response.finish_reason == "STOP"
        assert response.model == "gemini-4-hydrogen"
        assert response.latency_ms >= 0

    async def test_thinking_tokens_are_billed_as_output(self) -> None:
        response = await provider(reply()).generate(req())

        assert response.usage is not None
        assert (response.usage.input_tokens, response.usage.output_tokens) == (120, 280)
        assert response.usage.source == "provider"

    async def test_missing_usage_metadata_gives_no_usage(self) -> None:
        body = ok_body()
        del body["usageMetadata"]

        response = await provider(reply(body=body)).generate(req())

        assert response.usage is None

    async def test_max_tokens_returns_the_truncated_text(self) -> None:
        body = ok_body()
        body["candidates"][0]["finishReason"] = "MAX_TOKENS"

        response = await provider(reply(body=body)).generate(req())

        assert response.finish_reason == "MAX_TOKENS"
        assert response.text == '{"title": "SOP"}'

    async def test_max_tokens_with_no_visible_text_returns_empty_text(self) -> None:
        body = ok_body()
        body["candidates"][0] = {
            "content": {"parts": [{"text": "thinking...", "thought": True}]},
            "finishReason": "MAX_TOKENS",
        }

        response = await provider(reply(body=body)).generate(req())

        assert response.text == ""

    @pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "LANGUAGE", "PROHIBITED_CONTENT"])
    async def test_blocking_finish_reasons_raise_content_blocked(self, reason: str) -> None:
        body = ok_body()
        body["candidates"][0]["finishReason"] = reason

        with pytest.raises(ContentBlockedError, match=reason):
            await provider(reply(body=body)).generate(req())

    async def test_blocked_prompt_raises_content_blocked(self) -> None:
        body = {"promptFeedback": {"blockReason": "SAFETY"}}

        with pytest.raises(ContentBlockedError, match="prompt blocked: SAFETY"):
            await provider(reply(body=body)).generate(req())

    @pytest.mark.parametrize(
        "body",
        [
            {"candidates": []},
            {},
            {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]},
        ],
    )
    async def test_missing_text_is_an_invalid_response(self, body: dict[str, Any]) -> None:
        with pytest.raises(InvalidResponseError):
            await provider(reply(body=body)).generate(req())

    async def test_non_json_body_is_an_invalid_response(self) -> None:
        server = Server(lambda _r: httpx.Response(200, text="<html>gateway</html>"))

        with pytest.raises(InvalidResponseError, match="not valid JSON"):
            await provider(server).generate(req())


class TestErrorMapping:
    async def test_429_with_retry_after_header(self) -> None:
        server = reply(429, {"error": {"code": 429, "message": "slow down"}}, {"Retry-After": "7"})

        with pytest.raises(RateLimitError) as exc:
            await provider(server).generate(req())

        assert exc.value.retry_after_s == 7.0
        assert "slow down" in str(exc.value)

    async def test_429_with_google_retry_info_detail(self) -> None:
        body = {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "30s"}
                ],
            }
        }

        with pytest.raises(RateLimitError) as exc:
            await provider(reply(429, body)).generate(req())

        assert exc.value.retry_after_s == 30.0

    async def test_429_without_hint(self) -> None:
        with pytest.raises(RateLimitError) as exc:
            await provider(reply(429, {"error": {"message": "x"}})).generate(req())

        assert exc.value.retry_after_s is None

    @pytest.mark.parametrize("status", [408, 500, 503, 504])
    async def test_transient_statuses(self, status: int) -> None:
        with pytest.raises(TransientProviderError) as exc:
            await provider(reply(status, {"error": {"message": "try later"}})).generate(req())

        assert exc.value.status_code == status

    @pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 501])
    async def test_permanent_statuses(self, status: int) -> None:
        body = {"error": {"code": "invalid_request", "message": "bad model name"}}

        with pytest.raises(PermanentProviderError, match="bad model name") as exc:
            await provider(reply(status, body)).generate(req())

        assert exc.value.status_code == status

    async def test_non_json_error_body_uses_truncated_text(self) -> None:
        server = Server(lambda _r: httpx.Response(502, text="Bad Gateway " * 100))

        with pytest.raises(TransientProviderError) as exc:
            await provider(server).generate(req())

        assert str(exc.value).startswith("HTTP 502: Bad Gateway")
        assert len(str(exc.value)) < 300

    async def test_connection_failure_is_transient(self) -> None:
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with pytest.raises(TransientProviderError, match="connection refused"):
            await provider(Server(refuse)).generate(req())

    async def test_read_timeout_is_a_provider_timeout(self) -> None:
        def stall(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        with pytest.raises(ProviderTimeoutError):
            await provider(Server(stall)).generate(req())

    async def test_api_key_never_appears_in_errors(self) -> None:
        body = {"error": {"message": f"echoing your key {KEY} back"}}

        with pytest.raises(PermanentProviderError) as exc:
            await provider(reply(401, body)).generate(req())

        assert KEY not in str(exc.value)
        assert "[REDACTED]" in str(exc.value)


class TestLifecycle:
    async def test_closes_client_it_created(self) -> None:
        gemini = GeminiProvider(model="gemini-4-hydrogen", api_key=KEY)

        await gemini.aclose()

        assert gemini._client.is_closed

    async def test_leaves_injected_client_open(self) -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(reply()))
        gemini = GeminiProvider(model="gemini-4-hydrogen", api_key=KEY, client=client)

        await gemini.aclose()

        assert not client.is_closed
        await client.aclose()

    def test_identifies_itself(self) -> None:
        gemini = GeminiProvider(model="gemini-4-neon", api_key=KEY)

        assert (gemini.name, gemini.model) == ("gemini", "gemini-4-neon")

    def test_rejects_unknown_thinking_level(self) -> None:
        with pytest.raises(ValueError, match="thinking_level"):
            GeminiProvider(model="gemini-4-neon", api_key=KEY, thinking_level="extreme")

    def test_requires_an_api_key(self) -> None:
        with pytest.raises(ValueError, match="api_key"):
            GeminiProvider(model="gemini-4-neon", api_key="")
