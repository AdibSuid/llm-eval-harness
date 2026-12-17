"""Adapter for any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI, Azure OpenAI,
vLLM, Ollama, LM Studio, ...). ``api_key=None`` suits keyless local servers."""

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

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatProvider:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        schema_mode: SchemaMode = "json",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._schema_mode = schema_mode
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout_s)

    @property
    def name(self) -> str:
        return "openai-compat"

    @property
    def model(self) -> str:
        return self._model

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        data, latency_ms = await post_json(
            self._client,
            f"{self._base_url}/chat/completions",
            headers=headers,
            body=self._body(request),
            secrets=(self._api_key,) if self._api_key else (),
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise InvalidResponseError("response has no choices")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise InvalidResponseError("choice has no message")
        finish = choice.get("finish_reason")
        finish_reason = finish if isinstance(finish, str) else None
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal:
            raise ContentBlockedError(f"model refused: {refusal}")
        if finish_reason == "content_filter":
            raise ContentBlockedError("generation stopped: content_filter")
        content = message.get("content")
        if not isinstance(content, str):
            raise InvalidResponseError("choice has no text content")
        model = data.get("model")
        return GenerationResponse(
            text=content,
            usage=_usage(data),
            latency_ms=latency_ms,
            model=model if isinstance(model, str) else self._model,
            finish_reason=finish_reason,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _body(self, request: GenerationRequest) -> dict[str, Any]:
        messages = [{"role": "system", "content": request.system}] if request.system else []
        messages.append({"role": "user", "content": request.user})
        body: dict[str, Any] = {"model": self._model, "messages": messages}
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            # max_tokens rather than max_completion_tokens: the widest-supported name
            # across OpenAI-compatible servers.
            body["max_tokens"] = request.max_output_tokens
        if request.seed is not None:
            body["seed"] = request.seed
        if self._schema_mode == "json":
            body["response_format"] = {"type": "json_object"}
        elif self._schema_mode == "json_schema" and request.response_schema is not None:
            # strict=False: OpenAI strict mode requires every property to be required,
            # which optional fields in our Pydantic schemas do not satisfy.
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "schema": request.response_schema,
                    "strict": False,
                },
            }
        return body


def _usage(data: dict[str, Any]) -> TokenUsage | None:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return TokenUsage(input_tokens=prompt, output_tokens=completion)
