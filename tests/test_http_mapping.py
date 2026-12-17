"""Edge cases of the HTTP error mapping shared by the vendor adapters."""

from typing import Any

import httpx
import pytest

from evalharness.providers._http import post_json, redact
from evalharness.providers.base import (
    InvalidResponseError,
    RateLimitError,
    TransientProviderError,
)

pytestmark = pytest.mark.anyio


async def call(
    status: int, *, json: Any = None, text: str | None = None, headers: Any = None
) -> Any:
    def handler(_request: httpx.Request) -> httpx.Response:
        if text is not None:
            return httpx.Response(status, text=text, headers=headers)
        return httpx.Response(status, json=json, headers=headers)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await post_json(client, "https://api.test/x", headers={}, body={}, secrets=())


async def test_success_body_must_be_a_json_object() -> None:
    with pytest.raises(InvalidResponseError, match="not a JSON object"):
        await call(200, json=[1, 2, 3])


async def test_error_without_message_falls_back_to_the_error_object() -> None:
    with pytest.raises(TransientProviderError, match=r'HTTP 500: \{"code": 500\}'):
        await call(500, json={"error": {"code": 500}})


async def test_http_date_retry_after_is_ignored() -> None:
    headers = {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}

    with pytest.raises(RateLimitError) as exc:
        await call(429, json={"error": {"message": "x"}}, headers=headers)

    assert exc.value.retry_after_s is None


async def test_unparseable_retry_info_is_ignored() -> None:
    details = [
        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "RATE_LIMIT_EXCEEDED"},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "soon"},
        "not-an-object",
    ]

    with pytest.raises(RateLimitError) as exc:
        await call(429, json={"error": {"message": "x", "details": details}})

    assert exc.value.retry_after_s is None


def test_redact_replaces_every_secret_and_skips_empty_ones() -> None:
    assert redact("a-KEY1-b-KEY2", ("KEY1", "", "KEY2")) == "a-[REDACTED]-b-[REDACTED]"
