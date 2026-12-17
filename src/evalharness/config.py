"""Run configuration: one TOML file describing dataset, prompts, target, judge and evaluators.

Relative paths resolve against the config file's directory, so a config works from
any working directory. API keys never appear in a config: it names the environment
variable (``api_key_env``), and the key is read from the environment only when a
provider is built. The validated config is saved with every run, so ``schema_mode``,
thinking level and sampling settings are part of the run record.
"""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import httpx
from pydantic import (
    Field,
    JsonValue,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

from evalharness.dataset import Dataset
from evalharness.evaluators.judge import mock_rubric_responder
from evalharness.providers.base import Provider, SchemaMode
from evalharness.providers.gemini import GeminiProvider
from evalharness.providers.mock import (
    DegradedResponder,
    MockProvider,
    Responder,
    reference_responder,
)
from evalharness.providers.openai_compat import OpenAICompatProvider
from evalharness.providers.retry import RetryPolicy
from evalharness.schemas import (
    FiniteNonNegFloat,
    NonBlankStr,
    Slug,
    StrictModel,
    validation_messages,
)

ProviderName = Literal["gemini", "openai-compat", "mock"]
ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
EnvVarName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]

_DEFAULT_SCHEMA_MODE: dict[str, SchemaMode | None] = {
    "gemini": "json_schema",
    "openai-compat": "json",
    "mock": None,
}


class ConfigError(ValueError):
    """The config file is unreadable or invalid, or a provider cannot be built from it."""


class RetryConfig(StrictModel):
    max_attempts: PositiveInt = 3
    base_delay_s: FiniteNonNegFloat = 1.0
    max_delay_s: FiniteNonNegFloat = 30.0
    attempt_timeout_s: PositiveFloat = 60.0

    @model_validator(mode="after")
    def _check(self) -> Self:
        self.policy()  # RetryPolicy enforces its own invariants
        return self

    def policy(self) -> RetryPolicy:
        return RetryPolicy(
            max_attempts=self.max_attempts,
            base_delay_s=self.base_delay_s,
            max_delay_s=self.max_delay_s,
            attempt_timeout_s=self.attempt_timeout_s,
        )


class ModelConfig(StrictModel):
    """A model endpoint: used for both [target] and [judge]."""

    provider: ProviderName
    model: NonBlankStr
    api_key_env: EnvVarName | None = None
    base_url: NonBlankStr | None = None
    schema_mode: SchemaMode | None = None
    """Defaults per provider: gemini json_schema, openai-compat json, mock none."""
    thinking_level: ThinkingLevel | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: PositiveInt | None = None
    seed: int | None = None
    timeout_s: PositiveFloat = 120.0
    retry: RetryConfig = Field(default_factory=RetryConfig)
    mock_mode: Literal["reference", "degraded"] | None = None
    mock_seed: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _provider_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("provider") not in _DEFAULT_SCHEMA_MODE:
            return data
        filled = dict(data)
        provider = filled["provider"]
        if filled.get("schema_mode") is None:
            filled["schema_mode"] = _DEFAULT_SCHEMA_MODE[provider]
        if provider == "mock":
            filled.setdefault("mock_mode", "reference")
            filled.setdefault("mock_seed", 0)
        return filled

    @model_validator(mode="after")
    def _check_provider_options(self) -> Self:
        if self.provider == "gemini" and self.api_key_env is None:
            raise ValueError("gemini needs api_key_env (the name of the env var holding the key)")
        if self.provider == "mock":
            for name in ("api_key_env", "base_url", "thinking_level"):
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} is not used by the mock provider")
        else:
            if self.mock_mode is not None or self.mock_seed is not None:
                raise ValueError("mock_mode and mock_seed apply only to the mock provider")
            if self.thinking_level is not None and self.provider != "gemini":
                raise ValueError("thinking_level is only supported by the gemini provider")
        return self

    @property
    def effective_schema_mode(self) -> SchemaMode | None:
        return self.schema_mode

    def params(self) -> dict[str, JsonValue]:
        """Settings recorded in the run summary (never secrets: only the env var's name)."""
        recorded: dict[str, JsonValue] = {}
        for name in (
            "schema_mode",
            "thinking_level",
            "temperature",
            "max_output_tokens",
            "seed",
            "base_url",
            "mock_mode",
            "mock_seed",
        ):
            value = getattr(self, name)
            if value is not None:
                recorded[name] = value
        if self.provider != "mock":
            recorded["timeout_s"] = self.timeout_s
            recorded["max_attempts"] = self.retry.max_attempts
        return recorded


class RunSection(StrictModel):
    name: Slug
    dataset: NonBlankStr
    prompts: NonBlankStr
    """Directory holding one ``<task>.md`` template per task in the dataset."""
    out_dir: NonBlankStr = "runs"
    concurrency: PositiveInt = Field(default=4, le=64)
    case_timeout_s: PositiveFloat = 300.0
    """Deadline per case, covering all retries of the target call."""


class EvaluatorsConfig(StrictModel):
    schema_validity: bool = True
    task_constraints: bool = True
    rubric_judge: bool = True
    latency_slo_ms: PositiveFloat | None = None
    cost_budget_usd: PositiveFloat | None = None


class RunConfig(StrictModel):
    run: RunSection
    target: ModelConfig
    judge: ModelConfig | None = None
    evaluators: EvaluatorsConfig = Field(default_factory=EvaluatorsConfig)

    @model_validator(mode="after")
    def _judge_present(self) -> Self:
        if self.evaluators.rubric_judge and self.judge is None:
            raise ValueError("evaluators.rubric_judge = true needs a [judge] section")
        return self


@dataclass(frozen=True, slots=True)
class LoadedConfig:
    path: Path
    config: RunConfig

    def _resolve(self, value: str) -> Path:
        return self.path.parent / value

    @property
    def dataset_path(self) -> Path:
        return self._resolve(self.config.run.dataset)

    @property
    def prompts_dir(self) -> Path:
        return self._resolve(self.config.run.prompts)

    @property
    def out_dir(self) -> Path:
        return self._resolve(self.config.run.out_dir)

    def with_target_overrides(self, **updates: Any) -> "LoadedConfig":
        """A copy with [target] fields replaced, validated like the file itself."""
        data = self.config.model_dump()
        data["target"] = {**data["target"], **updates}
        return LoadedConfig(self.path, _validate(data, self.path))


def load_config(path: Path) -> LoadedConfig:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config ({exc.strerror})") from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from None
    return LoadedConfig(path, _validate(data, path))


def _validate(data: dict[str, Any], path: Path) -> RunConfig:
    try:
        return RunConfig.model_validate(data)
    except ValidationError as exc:
        lines = "\n".join(f"  {line}" for line in validation_messages(exc))
        raise ConfigError(f"{path}: invalid config:\n{lines}") from None


def build_target(
    spec: ModelConfig,
    *,
    env: Mapping[str, str],
    dataset: Dataset,
    http_client: httpx.AsyncClient | None = None,
) -> Provider:
    if spec.provider == "mock":
        refs = {c.id: c.reference_output for c in dataset if c.reference_output is not None}
        if spec.mock_mode == "degraded":
            return MockProvider(DegradedResponder(refs, seed=spec.mock_seed or 0), model=spec.model)
        return MockProvider(reference_responder(refs), model=spec.model)
    return _build_http_provider(spec, env, http_client)


def build_judge(
    spec: ModelConfig,
    *,
    env: Mapping[str, str],
    http_client: httpx.AsyncClient | None = None,
    mock_responder: Responder | None = None,
) -> Provider:
    """A judge provider. A mock judge must answer in its role's verdict format, so callers
    other than the rubric judge pass their own ``mock_responder``."""
    if spec.provider == "mock":
        return MockProvider(mock_responder or mock_rubric_responder(), model=spec.model)
    return _build_http_provider(spec, env, http_client)


def _api_key(spec: ModelConfig, env: Mapping[str, str]) -> str | None:
    if spec.api_key_env is None:
        return None
    value = env.get(spec.api_key_env, "").strip()
    if not value:
        raise ConfigError(
            f"{spec.api_key_env} is not set: put it in a local .env file (never commit it) "
            "or export it in your shell"
        )
    return value


def _build_http_provider(
    spec: ModelConfig, env: Mapping[str, str], client: httpx.AsyncClient | None
) -> Provider:
    key = _api_key(spec, env)
    optional: dict[str, Any] = {} if spec.base_url is None else {"base_url": spec.base_url}
    if spec.provider == "gemini":
        assert key is not None  # enforced by ModelConfig validation
        return GeminiProvider(
            model=spec.model,
            api_key=key,
            schema_mode=spec.schema_mode or "json_schema",
            thinking_level=spec.thinking_level,
            client=client,
            timeout_s=spec.timeout_s,
            **optional,
        )
    return OpenAICompatProvider(
        model=spec.model,
        api_key=key,
        schema_mode=spec.schema_mode or "json",
        client=client,
        timeout_s=spec.timeout_s,
        **optional,
    )
