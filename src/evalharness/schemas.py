"""Core data contracts for the harness.

Every model here is *strict* (no type coercion), *frozen* and rejects unknown
fields. A typo in a golden dataset, or a run artifact written by a different
harness version, fails loudly at the boundary instead of silently skewing scores.
"""

import math
from datetime import UTC, datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _duplicates(values: list[str]) -> list[str]:
    return sorted({v for v in values if values.count(v) > 1})


def _unique(values: list[str]) -> list[str]:
    if dupes := _duplicates(values):
        raise ValueError(f"duplicate values: {dupes}")
    return values


Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
"""Lower-case identifier for cases, evaluators and providers."""

RunId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
TaskName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Tag = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")]
NonBlankStr = Annotated[str, AfterValidator(_not_blank)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{7,40}$")]
UnitFloat = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
FiniteNonNegFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

Provenance = Literal["synthetic", "human_authored", "production_redacted"]
ResultStatus = Literal["ok", "error", "timeout"]


class StrictModel(BaseModel):
    """Base for every harness contract: strict, immutable, closed."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class EvalCase(StrictModel):
    """One golden test case: a task input plus what "good" looks like."""

    id: Slug
    task: TaskName
    description: NonBlankStr | None = None
    input: dict[str, JsonValue]
    reference_output: dict[str, JsonValue] | None = None
    criteria: Annotated[list[NonBlankStr], AfterValidator(_unique)] = Field(default_factory=list)
    tags: Annotated[list[Tag], AfterValidator(_unique)] = Field(default_factory=list)
    provenance: Provenance


class TokenUsage(StrictModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    source: Literal["provider", "estimated"] = "provider"
    """``provider``: counts reported by the API. ``estimated``: a local heuristic (mock runs)."""

    @property
    def total_tokens(self) -> int:
        # A property, not a computed_field: serializing it would break reloads under extra="forbid".
        return self.input_tokens + self.output_tokens


class Score(StrictModel):
    """One evaluator's verdict on one case. ``value`` is normalised to [0, 1]."""

    evaluator: Slug
    value: UnitFloat
    passed: bool | None = None
    reason: str | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)
    usage: TokenUsage | None = None
    """Tokens spent producing this score (model-based evaluators only, e.g. a judge)."""
    cost_usd: FiniteNonNegFloat | None = None
    """List-price cost of those tokens; None if unknown (unpriced model, estimated usage)."""

    @model_validator(mode="after")
    def _check_cost(self) -> Self:
        _check_cost_has_usage(self.cost_usd, self.usage)
        return self


class EvalResult(StrictModel):
    """The outcome of running one case against one target in one run."""

    run_id: RunId
    case_id: Slug
    status: ResultStatus
    raw_output: str | None = None
    output: dict[str, JsonValue] | None = None
    error: str | None = None
    latency_ms: FiniteNonNegFloat | None = None
    usage: TokenUsage | None = None
    cost_usd: FiniteNonNegFloat | None = None
    attempts: PositiveInt = 1
    scores: list[Score] = Field(default_factory=list)
    evaluator_errors: dict[Slug, NonBlankStr] = Field(default_factory=dict)
    """Evaluators that failed to produce a score (e.g. judge outage). Not a model failure."""

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.status == "ok" and self.error is not None:
            raise ValueError("error must be null when status is 'ok'")
        if self.status != "ok" and not (self.error and self.error.strip()):
            raise ValueError(f"an error message is required when status is '{self.status}'")
        _reject_duplicate_evaluators([s.evaluator for s in self.scores])
        if both := sorted({s.evaluator for s in self.scores} & self.evaluator_errors.keys()):
            raise ValueError(f"evaluator(s) {both} have both a score and an error")
        return self


class DatasetRef(StrictModel):
    """Identifies the exact dataset content a run was evaluated against."""

    name: NonBlankStr
    sha256: Sha256Hex
    n_cases: PositiveInt


class TargetConfig(StrictModel):
    """What was evaluated: provider, model, prompt version and sampling params."""

    provider: Slug
    model: NonBlankStr
    prompt_version: str | None = None
    params: dict[str, JsonValue] = Field(default_factory=dict)


class StatusCounts(StrictModel):
    ok: NonNegativeInt = 0
    error: NonNegativeInt = 0
    timeout: NonNegativeInt = 0

    @property
    def total(self) -> int:
        return self.ok + self.error + self.timeout


class EvaluatorAggregate(StrictModel):
    evaluator: Slug
    n_scored: NonNegativeInt
    n_errors: NonNegativeInt = 0
    mean: UnitFloat | None = None
    pass_rate: UnitFloat | None = None
    usage: TokenUsage | None = None
    """Tokens this evaluator spent; None if it makes no model calls."""
    cost_usd: FiniteNonNegFloat | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        _check_cost_has_usage(self.cost_usd, self.usage)
        if self.n_scored == 0 and (self.mean is not None or self.pass_rate is not None):
            raise ValueError("mean and pass_rate must be null when n_scored is 0")
        if self.n_scored > 0 and self.mean is None:
            raise ValueError("mean is required when n_scored > 0")
        return self


class RunSummary(StrictModel):
    """Aggregate, reproducible record of one evaluation run."""

    schema_version: Literal[2] = 2
    """2: costs split into target, judge and total (v1 had a target-only "total")."""
    run_id: RunId
    created_at: AwareDatetime
    harness_version: NonBlankStr
    git_sha: GitSha | None = None
    dataset: DatasetRef
    target: TargetConfig
    judge: TargetConfig | None = None
    counts: StatusCounts
    latency_ms_p50: FiniteNonNegFloat | None = None
    latency_ms_p95: FiniteNonNegFloat | None = None
    target_usage: TokenUsage | None = None
    target_cost_usd: FiniteNonNegFloat | None = None
    """None unless every successful target call was priced from provider-reported usage."""
    judge_usage: TokenUsage | None = None
    judge_cost_usd: FiniteNonNegFloat | None = None
    """Model-based evaluators (the judge). None without a judge, or if any call is unpriced."""
    total_cost_usd: FiniteNonNegFloat | None = None
    """target + judge. None if either part is unknown. All costs are lower bounds: APIs
    report no usage for failed attempts."""
    aggregates: list[EvaluatorAggregate] = Field(default_factory=list)

    @field_validator("created_at")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.counts.total != self.dataset.n_cases:
            raise ValueError(
                f"status counts total ({self.counts.total}) must equal "
                f"dataset.n_cases ({self.dataset.n_cases})"
            )
        _reject_duplicate_evaluators([a.evaluator for a in self.aggregates])
        for agg in self.aggregates:
            if agg.n_scored + agg.n_errors > self.dataset.n_cases:
                raise ValueError(
                    f"aggregate '{agg.evaluator}' n_scored ({agg.n_scored}) + n_errors "
                    f"({agg.n_errors}) exceeds dataset.n_cases ({self.dataset.n_cases})"
                )
        p50, p95 = self.latency_ms_p50, self.latency_ms_p95
        if p50 is not None and p95 is not None and p50 > p95:
            raise ValueError(f"latency_ms_p50 ({p50}) must not exceed latency_ms_p95 ({p95})")
        self._check_costs()
        return self

    def _check_costs(self) -> None:
        if self.judge is None and self.judge_cost_usd is not None:
            raise ValueError("judge_cost_usd is set but no judge is configured")
        if self.total_cost_usd is None:
            return
        if self.target_cost_usd is None:
            raise ValueError("total_cost_usd needs target_cost_usd")
        if self.judge is not None and self.judge_cost_usd is None:
            raise ValueError("total_cost_usd needs judge_cost_usd when a judge is configured")
        expected = self.target_cost_usd + (self.judge_cost_usd or 0.0)
        if not math.isclose(self.total_cost_usd, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"total_cost_usd ({self.total_cost_usd}) must equal target_cost_usd + "
                f"judge_cost_usd ({expected})"
            )


def _check_cost_has_usage(cost_usd: float | None, usage: TokenUsage | None) -> None:
    if cost_usd is not None and usage is None:
        raise ValueError("cost_usd needs usage: a cost is only ever derived from token counts")


def _reject_duplicate_evaluators(names: list[str]) -> None:
    if dupes := _duplicates(names):
        raise ValueError(f"duplicate evaluator names: {dupes}")


def validation_messages(exc: ValidationError) -> list[str]:
    """One ``dotted.path: message`` line per error, for human-facing error reports."""
    return [
        f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
        for err in exc.errors(include_url=False)
    ]
