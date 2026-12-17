"""Regression gate: threshold rules over a run diff.

Each rule names a metric from the diff and one or more checks:

- ``min`` / ``max``: absolute bounds on the candidate's value.
- ``max_drop``: largest allowed fall from baseline to candidate (higher-is-better metrics).
- ``max_increase`` / ``max_increase_pct``: largest allowed rise (lower-is-better metrics).

The gate fails closed. A check whose value is missing (for example an unpriced cost)
fails unless the rule sets ``allow_missing = true``, and a metric name the diff does
not have always fails, so a typo can never pass silently.
"""

import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator

from evalharness.diff import MetricDelta, RunDiff
from evalharness.schemas import FiniteNonNegFloat, NonBlankStr, StrictModel, validation_messages

CheckName = Literal["min", "max", "max_drop", "max_increase", "max_increase_pct"]
CHECKS: tuple[CheckName, ...] = ("min", "max", "max_drop", "max_increase", "max_increase_pct")
_EPS = 1e-9  # absorbs float rounding, e.g. 0.9 - 0.85 == 0.05000000000000004


class GateError(ValueError):
    """The gate file is unreadable or invalid."""


class GateRule(StrictModel):
    metric: NonBlankStr
    min: float | None = None
    max: float | None = None
    max_drop: FiniteNonNegFloat | None = None
    max_increase: FiniteNonNegFloat | None = None
    max_increase_pct: FiniteNonNegFloat | None = None
    allow_missing: bool = False
    note: str | None = None
    """Why this threshold exists; shown in reports."""

    @model_validator(mode="after")
    def _has_a_check(self) -> Self:
        if all(getattr(self, name) is None for name in CHECKS):
            raise ValueError(f"rule for {self.metric!r} needs at least one of {list(CHECKS)}")
        return self


class GateConfig(StrictModel):
    rules: list[GateRule] = Field(validation_alias="rule", min_length=1)


class CheckResult(StrictModel):
    metric: NonBlankStr
    check: CheckName
    threshold: float
    observed: float | None
    """The value compared with the threshold: the candidate's value, or the change."""
    status: Literal["pass", "fail", "skipped"]
    message: NonBlankStr
    note: str | None = None


class GateResult(StrictModel):
    passed: bool
    checks: list[CheckResult]


def load_gate(path: Path) -> GateConfig:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateError(f"{path}: cannot read gate ({exc.strerror})") from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise GateError(f"{path}: invalid TOML: {exc}") from None
    try:
        return GateConfig.model_validate(data)
    except ValidationError as exc:
        lines = "\n".join(f"  {line}" for line in validation_messages(exc))
        raise GateError(f"{path}: invalid gate:\n{lines}") from None


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def _observe(check: CheckName, m: MetricDelta) -> float | None:
    """The value a check compares: the candidate, or its change from the baseline.
    A percentage rise from a baseline of 0 is infinite unless the candidate is also 0."""
    base, cand = m.baseline, m.candidate
    if check in ("min", "max"):
        return cand
    if base is None or cand is None:
        return None
    if check == "max_drop":
        return base - cand
    if check == "max_increase":
        return cand - base
    if base == 0:
        return 0.0 if cand <= 0 else float("inf")
    return (cand - base) / abs(base) * 100


def _check(rule: GateRule, check: CheckName, threshold: float, m: MetricDelta) -> CheckResult:
    observed = _observe(check, m)

    def result(status: Literal["pass", "fail", "skipped"], message: str) -> CheckResult:
        finite = observed if observed is None or observed != float("inf") else None
        return CheckResult(
            metric=rule.metric,
            check=check,
            threshold=threshold,
            observed=finite,
            status=status,
            message=message,
            note=rule.note,
        )

    if observed is None:
        if rule.allow_missing:
            return result("skipped", f"{rule.metric}: value missing; skipped (allow_missing)")
        return result(
            "fail",
            f"{rule.metric}: value missing, so {check} cannot be checked "
            "(set allow_missing = true to skip it)",
        )
    if check == "min":
        ok, text = observed >= threshold - _EPS, f"is {_fmt(observed)}, minimum {_fmt(threshold)}"
    elif check == "max":
        ok, text = observed <= threshold + _EPS, f"is {_fmt(observed)}, maximum {_fmt(threshold)}"
    elif check == "max_drop":
        ok = observed <= threshold + _EPS
        text = f"dropped {_fmt(observed)}, allowed {_fmt(threshold)}"
    elif check == "max_increase":
        ok = observed <= threshold + _EPS
        text = f"rose {_fmt(observed)}, allowed {_fmt(threshold)}"
    else:
        ok = observed <= threshold + _EPS
        rise = "from 0" if observed == float("inf") else f"{_fmt(observed)}%"
        text = f"rose {rise}, allowed {_fmt(threshold)}%"
    return result("pass" if ok else "fail", f"{rule.metric} {text}")


def evaluate_gate(diff: RunDiff, gate: GateConfig) -> GateResult:
    known = [m.metric for m in diff.metrics]
    checks: list[CheckResult] = []
    for rule in gate.rules:
        configured = [(c, t) for c in CHECKS if (t := getattr(rule, c)) is not None]
        metric = diff.metric(rule.metric)
        if metric is None:
            for check, threshold in configured:
                checks.append(
                    CheckResult(
                        metric=rule.metric,
                        check=check,
                        threshold=float(threshold),
                        observed=None,
                        status="fail",
                        message=f"unknown metric {rule.metric!r}; available: {', '.join(known)}",
                        note=rule.note,
                    )
                )
            continue
        checks += [_check(rule, check, float(threshold), metric) for check, threshold in configured]
    return GateResult(passed=all(c.status != "fail" for c in checks), checks=checks)
