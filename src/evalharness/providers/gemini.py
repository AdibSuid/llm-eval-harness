"""Google Gemini adapter for the REST ``generateContent`` endpoint, over httpx.

Field names follow Google's API reference (aistudio.google.com/api-reference/
generate-content and /docs/structured-output, /docs/thinking, read 2026-12-17).
A hand-written adapter rather than the SDK keeps retries in our policy, and it can
be tested offline against canned HTTP responses.
"""

from typing import Any

import httpx

from evalharness.providers._http import post_json
from evalharness.providers.base import (
    ContentBlockedError,
    GenerationRequest,
    GenerationResponse,
    InvalidResponseError,
    SchemaMode,
)
from evalharness.schemas import TokenUsage

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")

# finishReason values meaning "the model refused or was stopped by policy": not retryable.
_BLOCKING_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "LANGUAGE",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)


class GeminiProvider:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        schema_mode: SchemaMode = "json_schema",
        thinking_level: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiProvider requires a non-empty api_key")
        if thinking_level is not None and thinking_level.lower() not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {THINKING_LEVELS}, got {thinking_level!r}"
            )
        self._model = model
        self._api_key = api_key
        self._schema_mode = schema_mode
        self._thinking_level = thinking_level
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout_s)

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return self._model

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        data, latency_ms = await post_json(
            self._client,
            f"{self._base_url}/models/{self._model}:generateContent",
            # Header, not the ?key= query parameter: URLs end up in logs and proxies.
            headers={"x-goog-api-key": self._api_key},
            body=self._body(request),
            secrets=(self._api_key,),
        )
        text, finish_reason = _extract_text(data)
        model_version = data.get("modelVersion")
        return GenerationResponse(
            text=text,
            usage=_usage(data),
            latency_ms=latency_ms,
            model=model_version if isinstance(model_version, str) else self._model,
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _body(self, request: GenerationRequest) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if request.system:
            body["systemInstruction"] = {"parts": [{"text": request.system}]}
        body["contents"] = [{"role": "user", "parts": [{"text": request.user}]}]

        config: dict[str, Any] = {}
        if request.temperature is not None:
            config["temperature"] = request.temperature  # ignored by Gemini 3.6+ / 4 (per docs)
        if request.max_output_tokens is not None:
            config["maxOutputTokens"] = request.max_output_tokens
        if request.seed is not None:
            config["seed"] = request.seed
        if self._schema_mode in ("json", "json_schema"):
            config["responseMimeType"] = "application/json"
        if self._schema_mode == "json_schema" and request.response_schema is not None:
            config["responseJsonSchema"] = request.response_schema
        if self._thinking_level is not None:
            config["thinkingConfig"] = {"thinkingLevel": self._thinking_level.upper()}
        if config:
            body["generationConfig"] = config
        return body


def _extract_text(data: dict[str, Any]) -> tuple[str, str | None]:
    feedback = data.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise ContentBlockedError(f"prompt blocked: {feedback['blockReason']}")

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise InvalidResponseError("response has no candidates")
    candidate = candidates[0]
    finish = candidate.get("finishReason")
    finish_reason = finish if isinstance(finish, str) else None
    if finish_reason in _BLOCKING_FINISH_REASONS:
        raise ContentBlockedError(f"generation stopped: {finish_reason}")

    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    texts = [
        part["text"]
        for part in (parts if isinstance(parts, list) else [])
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    ]
    if not texts and finish_reason != "MAX_TOKENS":
        raise InvalidResponseError(f"candidate has no text (finishReason={finish_reason})")
    return "".join(texts), finish_reason


def _usage(data: dict[str, Any]) -> TokenUsage | None:
    meta = data.get("usageMetadata")
    if not isinstance(meta, dict) or not isinstance(meta.get("promptTokenCount"), int):
        return None
    # Thinking tokens are billed as output ("response pricing is the sum of output
    # tokens and thinking tokens", Gemini thinking docs).
    output = int(meta.get("candidatesTokenCount") or 0) + int(meta.get("thoughtsTokenCount") or 0)
    return TokenUsage(input_tokens=meta["promptTokenCount"], output_tokens=output)
