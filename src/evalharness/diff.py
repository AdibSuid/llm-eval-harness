"""Diff two runs of the same dataset: metric deltas, per-case changes, paired tests.

Two runs are comparable only if they were evaluated on the same dataset version and
cover the same cases. A changed judge (model or prompt) makes judge scores
incomparable, so it is refused unless explicitly allowed.

Per-case flips (``<evaluator>.regressed`` / ``.improved``) and ``new_errors`` are
exposed as ordinary metrics, so gate rules treat them like any other number. Paired
comparisons only count cases scored on both sides; calls that started failing are
counted by ``new_errors`` instead.
"""

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import AwareDatetime, Field, NonNegativeInt

from evalharness.runner import LoadedRun
from evalharness.schemas import (
    DatasetRef,
    EvalResult,
    GitSha,
    NonBlankStr,
    RunId,
    RunSummary,
    Slug,
    StrictModel,
    TargetConfig,
    UnitFloat,
)

Better = Literal["higher", "lower"]
ChangeKind = Literal["regressed", "improved", "score_down", "score_up", "new_error", "fixed_error"]

_RUN_METRICS: tuple[tuple[str, Better], ...] = (
    ("error_rate", "lower"),
    ("timeout_rate", "lower"),
    ("new_errors", "lower"),
    ("latency_ms_p50", "lower"),
    ("latency_ms_p95", "lower"),
    ("target_cost_usd", "lower"),
    ("judge_cost_usd", "lower"),
    ("total_cost_usd", "lower"),
)


class DiffError(ValueError):
    """The two runs cannot be compared meaningfully."""


class RunRef(StrictModel):
    run_id: RunId
    created_at: AwareDatetime
    git_sha: GitSha | None
    target: TargetConfig
    judge: TargetConfig | None


class MetricDelta(StrictModel):
    metric: NonBlankStr
    better: Better
    baseline: float | None
    """None for per-case counts (they exist only as a comparison) or unknown values."""
    candidate: float | None
    delta: float | None
    """candidate - baseline, when both are known."""


class CaseChange(StrictModel):
    case_id: Slug
    kind: ChangeKind
    evaluator: Slug | None = None
    baseline_value: float | None = None
    candidate_value: float | None = None
    reason: str | None = None
    """The candidate's score reason, or its error message."""


class PairedTest(StrictModel):
    """Exact McNemar test on cases whose pass/fail verdict flipped. Informational only."""

    evaluator: Slug
    regressed: NonNegativeInt
    improved: NonNegativeInt
    p_value: UnitFloat | None
    """Two-sided; None when no case flipped."""


class RunDiff(StrictModel):
    schema_version: Literal[1] = 1
    dataset: DatasetRef
    baseline: RunRef
    candidate: RunRef
    metrics: list[MetricDelta]
    changes: list[CaseChange] = Field(default_factory=list)
    paired_tests: list[PairedTest] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def metric(self, name: str) -> MetricDelta | None:
        return next((m for m in self.metrics if m.metric == name), None)


def mcnemar_exact(regressed: int, improved: int) -> float | None:
    """Two-sided exact McNemar p-value: a binomial test on the discordant pairs."""
    n = regressed + improved
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(regressed, improved) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _ref(summary: RunSummary) -> RunRef:
    return RunRef(
        run_id=summary.run_id,
        created_at=summary.created_at,
        git_sha=summary.git_sha,
        target=summary.target,
        judge=summary.judge,
    )


def _judge_identity(judge: TargetConfig | None) -> str:
    if judge is None:
        return "no judge"
    return f"{judge.provider}/{judge.model} prompt {judge.prompt_version}"


def _check_comparable(base: LoadedRun, cand: LoadedRun, allow_judge_change: bool) -> list[str]:
    a, b = base.summary, cand.summary
    if a.dataset.sha256 != b.dataset.sha256:
        raise DiffError(
            f"baseline and candidate were evaluated on different dataset versions "
            f"({a.dataset.sha256[:12]} vs {b.dataset.sha256[:12]}); "
            "regenerate the baseline with the current dataset"
        )
    base_ids = {r.case_id for r in base.results}
    cand_ids = {r.case_id for r in cand.results}
    if base_ids != cand_ids:
        raise DiffError(
            f"baseline and candidate cases differ: only in baseline {sorted(base_ids - cand_ids)}, "
            f"only in candidate {sorted(cand_ids - base_ids)}"
        )
    warnings = []
    before, after = _judge_identity(a.judge), _judge_identity(b.judge)
    if before != after:
        if not allow_judge_change:
            raise DiffError(
                f"judge changed ({before} -> {after}); judge scores are not comparable. "
                "Pass --allow-judge-change to compare anyway"
            )
        warnings.append(
            f"judge changed ({before} -> {after}): judge-based metrics are not like for like"
        )
    if "mock" in (a.target.provider, b.target.provider):
        warnings.append(
            "a target is the mock provider: this diff is a pipeline self-test, "
            "not a model comparison"
        )
    return warnings


def _run_value(summary: RunSummary, metric: str) -> float | None:
    n = summary.dataset.n_cases
    if metric == "error_rate":
        return summary.counts.error / n
    if metric == "timeout_rate":
        return summary.counts.timeout / n
    value = getattr(summary, metric)
    return None if value is None else float(value)


def _delta(base: float | None, cand: float | None) -> float | None:
    return None if base is None or cand is None else cand - base


def _evaluators(base: RunSummary, cand: RunSummary) -> list[str]:
    names = [a.evaluator for a in base.aggregates]
    return names + [a.evaluator for a in cand.aggregates if a.evaluator not in names]


def _case_changes(
    base: EvalResult, cand: EvalResult, evaluators: Sequence[str]
) -> list[CaseChange]:
    if base.status == "ok" and cand.status != "ok":
        return [CaseChange(case_id=cand.case_id, kind="new_error", reason=cand.error)]
    if base.status != "ok" and cand.status == "ok":
        return [CaseChange(case_id=cand.case_id, kind="fixed_error")]
    before = {s.evaluator: s for s in base.scores}
    after = {s.evaluator: s for s in cand.scores}
    changes = []
    for name in evaluators:
        if name not in before or name not in after:
            continue
        b, c = before[name], after[name]
        kind: ChangeKind | None = None
        if b.passed is not None and c.passed is not None and b.passed != c.passed:
            kind = "improved" if c.passed else "regressed"
        elif not math.isclose(b.value, c.value, abs_tol=1e-12):
            kind = "score_up" if c.value > b.value else "score_down"
        if kind is not None:
            changes.append(
                CaseChange(
                    case_id=cand.case_id,
                    kind=kind,
                    evaluator=name,
                    baseline_value=b.value,
                    candidate_value=c.value,
                    reason=c.reason,
                )
            )
    return changes


def diff_runs(
    baseline: LoadedRun, candidate: LoadedRun, *, allow_judge_change: bool = False
) -> RunDiff:
    warnings = _check_comparable(baseline, candidate, allow_judge_change)
    a, b = baseline.summary, candidate.summary
    evaluators = _evaluators(a, b)
    cand_by_id = {r.case_id: r for r in candidate.results}
    changes = [
        change
        for base_result in baseline.results
        for change in _case_changes(base_result, cand_by_id[base_result.case_id], evaluators)
    ]

    def count(kind: ChangeKind, evaluator: str | None = None) -> int:
        return sum(c.kind == kind and c.evaluator == evaluator for c in changes)

    metrics = []
    for name, better in _RUN_METRICS:
        if name == "new_errors":
            metrics.append(
                MetricDelta(
                    metric=name,
                    better=better,
                    baseline=None,
                    candidate=float(count("new_error")),
                    delta=None,
                )
            )
            continue
        base_value, cand_value = _run_value(a, name), _run_value(b, name)
        metrics.append(
            MetricDelta(
                metric=name,
                better=better,
                baseline=base_value,
                candidate=cand_value,
                delta=_delta(base_value, cand_value),
            )
        )
    base_aggs = {agg.evaluator: agg for agg in a.aggregates}
    cand_aggs = {agg.evaluator: agg for agg in b.aggregates}
    paired = []
    for name in evaluators:
        for field in ("mean", "pass_rate"):
            base_agg, cand_agg = base_aggs.get(name), cand_aggs.get(name)
            base_value = None if base_agg is None else getattr(base_agg, field)
            cand_value = None if cand_agg is None else getattr(cand_agg, field)
            metrics.append(
                MetricDelta(
                    metric=f"{name}.{field}",
                    better="higher",
                    baseline=base_value,
                    candidate=cand_value,
                    delta=_delta(base_value, cand_value),
                )
            )
        regressed, improved = count("regressed", name), count("improved", name)
        for field, better, value in (
            ("regressed", "lower", regressed),
            ("improved", "higher", improved),
        ):
            metrics.append(
                MetricDelta(
                    metric=f"{name}.{field}",
                    better=better,
                    baseline=None,
                    candidate=float(value),
                    delta=None,
                )
            )
        paired.append(
            PairedTest(
                evaluator=name,
                regressed=regressed,
                improved=improved,
                p_value=mcnemar_exact(regressed, improved),
            )
        )
    return RunDiff(
        dataset=a.dataset,
        baseline=_ref(a),
        candidate=_ref(b),
        metrics=metrics,
        changes=changes,
        paired_tests=paired,
        warnings=warnings,
    )
