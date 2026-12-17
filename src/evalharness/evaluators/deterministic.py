"""Deterministic evaluators: schema validity, task constraints, latency SLO, cost budget.

All of them skip results whose call failed (status != "ok"): those are already
counted in the run's status counts, and scoring them again would double-count.
"""

from pydantic import BaseModel, JsonValue, ValidationError

from evalharness.jsonutil import parse_output
from evalharness.schemas import EvalCase, EvalResult, Score
from evalharness.tasks import TaskRegistry

_MAX_REASONS = 3


def _summarise(messages: list[str]) -> str:
    shown = "; ".join(messages[:_MAX_REASONS])
    hidden = len(messages) - _MAX_REASONS
    return f"{shown} (+{hidden} more)" if hidden > 0 else shown


def _validation_messages(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
        for err in exc.errors(include_url=False)
    ]


def _validated_output(registry: TaskRegistry, case: EvalCase, raw: str | None) -> BaseModel | None:
    parsed = parse_output(raw)
    if parsed.value is None:
        return None
    try:
        return registry.get(case.task).validate_output(parsed.value)
    except ValidationError:
        return None


class SchemaValidity:
    """1.0 if the raw output parses as a JSON object that satisfies the task's output model."""

    name = "schema-validity"

    def __init__(self, registry: TaskRegistry) -> None:
        self._registry = registry

    async def evaluate(self, case: EvalCase, result: EvalResult) -> Score | None:
        if result.status != "ok":
            return None
        parsed = parse_output(result.raw_output)
        details: dict[str, JsonValue] = {"fence_stripped": parsed.fence_stripped}
        if parsed.value is None:
            return Score(
                evaluator=self.name, value=0.0, passed=False, reason=parsed.error, details=details
            )
        try:
            self._registry.get(case.task).validate_output(parsed.value)
        except ValidationError as exc:
            reason = _summarise(_validation_messages(exc))
            return Score(
                evaluator=self.name, value=0.0, passed=False, reason=reason, details=details
            )
        reason = "valid (stripped a markdown code fence)" if parsed.fence_stripped else "valid"
        return Score(evaluator=self.name, value=1.0, passed=True, reason=reason, details=details)


class TaskConstraints:
    """1.0 if the output satisfies its task's semantic constraints against its own input.
    Not applicable to tasks without constraints. Schema-invalid output scores 0."""

    name = "task-constraints"

    def __init__(self, registry: TaskRegistry) -> None:
        self._registry = registry

    async def evaluate(self, case: EvalCase, result: EvalResult) -> Score | None:
        spec = self._registry.get(case.task)
        if spec.constraints is None or result.status != "ok":
            return None
        output = _validated_output(self._registry, case, result.raw_output)
        if output is None:
            return Score(
                evaluator=self.name,
                value=0.0,
                passed=False,
                reason="output failed schema validation; constraints not checked",
            )
        problems = spec.constraints(spec.validate_input(case.input), output)
        return Score(
            evaluator=self.name,
            value=0.0 if problems else 1.0,
            passed=not problems,
            reason=_summarise(problems) if problems else "all constraints satisfied",
            details={"problems": list(problems)},
        )


class LatencySLO:
    """Pass if the successful call's latency is at or under ``max_ms``."""

    name = "latency-slo"

    def __init__(self, *, max_ms: float) -> None:
        if max_ms <= 0:
            raise ValueError("LatencySLO max_ms must be > 0")
        self._max_ms = float(max_ms)

    async def evaluate(self, _case: EvalCase, result: EvalResult) -> Score | None:
        if result.status != "ok" or result.latency_ms is None:
            return None
        passed = result.latency_ms <= self._max_ms
        return Score(
            evaluator=self.name,
            value=1.0 if passed else 0.0,
            passed=passed,
            reason=f"{result.latency_ms:.0f} ms (SLO {self._max_ms:.0f} ms)",
            details={"latency_ms": result.latency_ms, "slo_ms": self._max_ms},
        )


class CostBudget:
    """Pass if the call's list-price cost is at or under ``max_usd``. Unknown cost: N/A."""

    name = "cost-budget"

    def __init__(self, *, max_usd: float) -> None:
        if max_usd <= 0:
            raise ValueError("CostBudget max_usd must be > 0")
        self._max_usd = float(max_usd)

    async def evaluate(self, _case: EvalCase, result: EvalResult) -> Score | None:
        if result.status != "ok" or result.cost_usd is None:
            return None
        passed = result.cost_usd <= self._max_usd
        return Score(
            evaluator=self.name,
            value=1.0 if passed else 0.0,
            passed=passed,
            reason=f"${result.cost_usd:.6f} (budget ${self._max_usd:.6f})",
            details={"cost_usd": result.cost_usd, "budget_usd": self._max_usd},
        )
