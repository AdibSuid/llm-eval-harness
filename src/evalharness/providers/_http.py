"""HTTP plumbing shared by vendor adapters: transport errors, status mapping, redaction."""

import json
import re
import time
from typing import Any

import httpx

from evalharness.providers.base import (
    InvalidResponseError,
    PermanentProviderError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    TransientProviderError,
)

_MAX_ERROR_CHARS = 200
_GOOGLE_DURATION = re.compile(r"^(\d+(?:\.\d+)?)s$")


def redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    secrets: tuple[str, ...],
) -> tuple[dict[str, Any], float]:
    """POST JSON and return (parsed body, latency_ms), mapping every failure to a ProviderError.

    Exceptions are raised ``from None``: httpx exceptions carry the request, whose
    headers include the API key, and tracebacks end up in CI logs.
    """
    start = time.perf_counter()
    try:
        response = await client.post(url, headers=headers, json=body)
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(redact(f"request timed out: {exc}", secrets)) from None
    except httpx.TransportError as exc:
        raise TransientProviderError(redact(f"connection failed: {exc}", secrets)) from None
    latency_ms = (time.perf_counter() - start) * 1000

    if not response.is_success:
        raise _status_error(response, secrets)
    try:
        data = response.json()
    except ValueError:
        raise InvalidResponseError("response body is not valid JSON") from None
    if not isinstance(data, dict):
        raise InvalidResponseError("response body is not a JSON object")
    return data, latency_ms


def _status_error(response: httpx.Response, secrets: tuple[str, ...]) -> ProviderError:
    status = response.status_code
    message = redact(f"HTTP {status}: {_error_message(response)}", secrets)
    if status == 429:
        return RateLimitError(message, retry_after_s=_retry_after(response))
    if status == 408 or (status >= 500 and status != 501):
        return TransientProviderError(message, status_code=status)
    return PermanentProviderError(message, status_code=status)


def _error_body(response: httpx.Response) -> dict[str, Any] | None:
    try:
        body = response.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else None


def _error_message(response: httpx.Response) -> str:
    error = _error_body(response)
    if error is not None and isinstance(error.get("message"), str):
        return str(error["message"])[:_MAX_ERROR_CHARS]
    if error is not None:
        return json.dumps(error)[:_MAX_ERROR_CHARS]
    return response.text[:_MAX_ERROR_CHARS].strip()


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait, from a numeric Retry-After header or Google's RetryInfo detail.
    Neither is guaranteed by Google's docs, so both are optional."""
    header = response.headers.get("retry-after")
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass  # HTTP-date form: not supported, fall through
    error = _error_body(response)
    details = error.get("details") if error is not None else None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            match = _GOOGLE_DURATION.match(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None
