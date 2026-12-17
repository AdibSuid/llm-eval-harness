"""Provider contract and error taxonomy.

A provider turns a :class:`GenerationRequest` into a :class:`GenerationResponse`.
Every failure is mapped to a :class:`ProviderError` subclass whose ``retryable``
flag is the only thing the retry loop looks at, so retry policy lives in one
place instead of being re-decided inside each vendor adapter.
"""

from typing import ClassVar, Literal, Protocol

from pydantic import Field, JsonValue, PositiveInt

from evalharness.schemas import FiniteNonNegFloat, StrictModel, TokenUsage

SchemaMode = Literal["none", "json", "json_schema"]
"""How a provider is asked for structured output: not at all, any JSON, or JSON matching a schema.
Enforced modes raise schema-validity scores, so the mode is recorded with every run."""


class GenerationRequest(StrictModel):
    system: str
    user: str
    response_schema: dict[str, JsonValue] | None = None
    """JSON Schema for the output. Providers enforce it only in json_schema mode."""
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    """None = provider default. Gemini 3.6+/4 models ignore it (per Google's docs)."""
    max_output_tokens: PositiveInt | None = None
    seed: int | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    """Tracing tags (e.g. case_id). Never sent to the model."""


class GenerationResponse(StrictModel):
    text: str
    usage: TokenUsage | None = None
    latency_ms: FiniteNonNegFloat
    model: str
    finish_reason: str | None = None


class ProviderError(Exception):
    """Base class. Unknown errors are not retried."""

    retryable: ClassVar[bool] = False

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RateLimitError(ProviderError):
    retryable = True

    def __init__(
        self, message: str, *, retry_after_s: float | None = None, status_code: int | None = 429
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after_s = retry_after_s


class TransientProviderError(ProviderError):
    """5xx, 408, dropped connections: worth retrying."""

    retryable = True


class ProviderTimeoutError(ProviderError):
    retryable = True


class PermanentProviderError(ProviderError):
    """Bad request, auth, missing model, no credits: retrying cannot help."""


class ContentBlockedError(ProviderError):
    """The provider refused to generate (safety, recitation, unsupported language, ...)."""


class InvalidResponseError(ProviderError):
    """A 2xx response whose envelope could not be understood."""


class Provider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    async def aclose(self) -> None: ...
