"""OpenAI-compatible /chat/completions adapter (OpenAI, Azure, vLLM, Ollama, ...)."""

import json
from typing import Any

import httpx
import pytest

from evalharness.providers.base import (
    ContentBlockedError,
    GenerationRequest,
    InvalidResponseError,
    PermanentProviderError,
    RateLimitError,
)
from evalharness.providers.openai_compat import OpenAICompatProvider

pytestmark = pytest.mark.anyio

KEY = "sk-test-SECRET"
SCHEMA: dict[str, Any] = {"type": "object", "properties": {"subject": {"type": "string"}}}


def ok_body(**message: Any) -> dict[str, Any]:
    msg = {"role": "assistant", "content": '{"subject": "Re: hi"}', **message}
    return {
        "id": "chatcmpl-1",
        "model": "local-model-v2",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
    }


class Server:
    def __init__(self, status: int = 200, body: Any = None, headers: dict[str, str] | None = None):
        self.requests: list[httpx.Request] = []
        self._response = (status, ok_body() if body is None else body, headers)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body, headers = self._response
        return httpx.Response(status, json=body, headers=headers)

    @property
    def body(self) -> dict[str, Any]:
        parsed: dict[str, Any] = json.loads(self.requests[-1].content)
        return parsed


def provider(server: Server, **kwargs: Any) -> OpenAICompatProvider:
    kwargs.setdefault("api_key", KEY)
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return OpenAICompatProvider(
        model="local-model", base_url="http://localhost:8000/v1", client=client, **kwargs
    )


def req(**overrides: Any) -> GenerationRequest:
    fields: dict[str, Any] = {"system": "sys", "user": "usr", "response_schema": SCHEMA}
    fields.update(overrides)
    return GenerationRequest(**fields)


async def test_posts_chat_completion_with_bearer_key() -> None:
    server = Server()

    await provider(server).generate(req(temperature=0.2, max_output_tokens=512, seed=3))

    sent = server.requests[0]
    assert str(sent.url) == "http://localhost:8000/v1/chat/completions"
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert server.body == {
        "model": "local-model",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "temperature": 0.2,
        "max_tokens": 512,
        "seed": 3,
        "response_format": {"type": "json_object"},
    }


async def test_keyless_local_servers_send_no_auth_header() -> None:
    server = Server()

    await provider(server, api_key=None).generate(req())

    assert "authorization" not in server.requests[0].headers


async def test_json_schema_mode_sends_non_strict_schema() -> None:
    server = Server()

    await provider(server, schema_mode="json_schema").generate(req())

    assert server.body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": SCHEMA, "strict": False},
    }


async def test_none_mode_sends_no_response_format() -> None:
    server = Server()

    await provider(server, schema_mode="none").generate(req())

    assert "response_format" not in server.body


async def test_parses_content_usage_and_model() -> None:
    response = await provider(Server()).generate(req())

    assert response.text == '{"subject": "Re: hi"}'
    assert response.model == "local-model-v2"
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (50, 12)


async def test_missing_usage_gives_no_usage() -> None:
    body = ok_body()
    del body["usage"]

    assert (await provider(Server(body=body)).generate(req())).usage is None


async def test_refusal_is_content_blocked() -> None:
    body = ok_body(content=None, refusal="I can't help with that.")

    with pytest.raises(ContentBlockedError, match="refused"):
        await provider(Server(body=body)).generate(req())


async def test_content_filter_is_content_blocked() -> None:
    body = ok_body()
    body["choices"][0]["finish_reason"] = "content_filter"

    with pytest.raises(ContentBlockedError, match="content_filter"):
        await provider(Server(body=body)).generate(req())


@pytest.mark.parametrize("body", [{"choices": []}, {}, {"choices": [{"message": {}}]}])
async def test_malformed_envelope_is_invalid(body: dict[str, Any]) -> None:
    with pytest.raises(InvalidResponseError):
        await provider(Server(body=body)).generate(req())


async def test_rate_limit_and_permanent_errors_share_the_http_mapping() -> None:
    with pytest.raises(RateLimitError) as exc:
        await provider(Server(429, {"error": {"message": "rl"}}, {"retry-after": "2"})).generate(
            req()
        )
    assert exc.value.retry_after_s == 2.0

    with pytest.raises(PermanentProviderError, match=r"model 'x' not found"):
        await provider(Server(404, {"error": {"message": "model 'x' not found"}})).generate(req())


async def test_identifies_itself_and_closes_owned_client() -> None:
    compat = OpenAICompatProvider(model="gpt-test", api_key=None)

    assert (compat.name, compat.model) == ("openai-compat", "gpt-test")
    await compat.aclose()
    assert compat._client.is_closed


async def test_choice_without_message_is_invalid() -> None:
    with pytest.raises(InvalidResponseError, match="no message"):
        await provider(Server(body={"choices": [{"finish_reason": "stop"}]})).generate(req())


async def test_non_integer_usage_is_ignored() -> None:
    body = ok_body()
    body["usage"] = {"prompt_tokens": "50", "completion_tokens": None}

    assert (await provider(Server(body=body)).generate(req())).usage is None


async def test_leaves_injected_client_open() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(Server()))
    compat = OpenAICompatProvider(model="m", api_key=None, client=client)

    await compat.aclose()

    assert not client.is_closed
    await client.aclose()
