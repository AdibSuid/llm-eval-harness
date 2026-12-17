"""Pairwise comparison of two runs evaluated on the same dataset.

For each case the two outputs are compared, cheapest check first:

1. validity: an output that failed or is schema-invalid loses to a valid one
   (two invalid outputs tie); no judge call.
2. identical: outputs equal as canonical JSON tie; no judge call.
3. judge: the judge sees the pair in both orders. Two agreeing verdicts decide the
   case; disagreeing verdicts are position bias, recorded as an inconsistent tie.

The summary reports run B's win rate over decisive cases, with a Wilson 95%
interval, so a small dataset cannot pass off a lucky streak as an improvement.
"""

import asyncio
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, JsonValue, NonNegativeInt, ValidationError

from evalharness.evaluators._output import summarise, validated_output
from evalharness.evaluators.base import EvaluatorError
from evalharness.jsonutil import canonical_json, inline_schema_refs, parse_output
from evalharness.pricing import PriceTable, sum_costs, sum_usage
from evalharness.prompts import PromptTemplate, criteria_block, json_block, read_json_block
from evalharness.providers.base import GenerationRequest, Provider
from evalharness.providers.mock import Responder
from evalharness.providers.retry import ProviderCallError, RetryPolicy, Sleep, call_with_retries
from evalharness.runner import LoadedRun, SamplingParams
from evalharness.schemas import (
    DatasetRef,
    EvalCase,
    EvalResult,
    FiniteNonNegFloat,
    NonBlankStr,
    RunId,
    Slug,
    StrictModel,
    TargetConfig,
    TokenUsage,
    UnitFloat,
    validation_messages,
)
from evalharness.tasks import TaskRegistry

PAIRWISE_PROMPT = "evaluators/prompts/pairwise_judge.md"
Z_95 = 1.959963984540054
_TAGS = ("task_input", "reference_output", "criteria", "criterion", "output_1", "output_2")

Winner = Literal["output_1", "output_2", "tie"]
Outcome = Literal["a", "b", "tie"]
_AS_A_FIRST: dict[Winner, Outcome] = {"output_1": "a", "output_2": "b", "tie": "tie"}
_AS_B_FIRST: dict[Winner, Outcome] = {"output_1": "b", "output_2": "a", "tie": "tie"}
Call = tuple[TokenUsage | None, float | None]
"""(usage, list-price cost) of one judge call."""


class PairwiseError(ValueError):
    """The two runs cannot be compared."""


class PairwiseVerdict(StrictModel):
    reasoning: NonBlankStr
    winner: Winner


VERDICT_SCHEMA: dict[str, JsonValue] = inline_schema_refs(PairwiseVerdict.model_json_schema())


class PairwiseCase(StrictModel):
    case_id: Slug
    outcome: Outcome | None
    """None when the judge failed for this case."""
    method: Literal["validity", "identical", "judge"]
    verdicts: list[Outcome] = Field(default_factory=list)
    """Judge verdicts mapped back to runs: [A shown first, B shown first]."""
    consistent: bool | None = None
    error: NonBlankStr | None = None
    judge_usage: TokenUsage | None = None
    """Tokens of both judge calls (judged cases only)."""
    judge_cost_usd: FiniteNonNegFloat | None = None


class PairwiseSummary(StrictModel):
    schema_version: Literal[1] = 1
    run_a: RunId
    run_b: RunId
    dataset: DatasetRef
    judge: TargetConfig
    n_cases: NonNegativeInt
    wins_a: NonNegativeInt
    wins_b: NonNegativeInt
    ties: NonNegativeInt
    n_errors: NonNegativeInt
    n_judged: NonNegativeInt
    """Cases decided by the judge (both orders returned a verdict)."""
    n_consistent: NonNegativeInt
    consistency_rate: UnitFloat | None
    """Share of judged cases where both orders agreed: a direct measure of position bias."""
    b_win_rate: UnitFloat | None
    """wins_b / (wins_a + wins_b): ties and errors excluded."""
    b_win_rate_ci95: tuple[UnitFloat, UnitFloat] | None
    judge_usage: TokenUsage | None = None
    judge_cost_usd: FiniteNonNegFloat | None = None
    """List-price judge cost; None if any judged case is unpriced, 0 if the judge was never
    called. A lower bound: calls that failed report no usage."""


@dataclass(frozen=True, slots=True)
class PairwiseReport:
    summary: PairwiseSummary
    cases: list[PairwiseCase]


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion; well-behaved for small n and p near 0/1."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At k=0 / k=n the bound is exactly 0 / 1; float rounding would otherwise land just off it.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def _by_case(run: LoadedRun, case_ids: list[str]) -> dict[str, EvalResult]:
    results = {r.case_id: r for r in run.results}
    if missing := [cid for cid in case_ids if cid not in results]:
        raise PairwiseError(f"run {run.summary.run_id!r} is missing results for {missing}")
    return results


async def compare_runs(
    run_a: LoadedRun,
    run_b: LoadedRun,
    *,
    cases: Sequence[EvalCase],
    registry: TaskRegistry,
    judge: Provider,
    retry: RetryPolicy | None = None,
    concurrency: int = 4,
    prompt: PromptTemplate | None = None,
    judge_params: Mapping[str, JsonValue] | None = None,
    judge_sampling: SamplingParams | None = None,
    prices: PriceTable | None = None,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random | None = None,
) -> PairwiseReport:
    sha_a, sha_b = run_a.summary.dataset.sha256, run_b.summary.dataset.sha256
    if sha_a != sha_b:
        raise PairwiseError(
            f"runs were evaluated on different datasets ({sha_a[:12]} vs {sha_b[:12]})"
        )
    case_ids = [c.id for c in cases]
    results_a, results_b = _by_case(run_a, case_ids), _by_case(run_b, case_ids)
    template = prompt or PromptTemplate.packaged(PAIRWISE_PROMPT)
    policy = retry or RetryPolicy()
    semaphore = asyncio.Semaphore(concurrency)

    sampling = judge_sampling or SamplingParams()

    async def ask(case: EvalCase, first: object, second: object) -> tuple[Winner, Call]:
        system, user = template.render(
            task=case.task,
            task_input=json_block(case.input, _TAGS),
            reference_output=(
                "(none provided)"
                if case.reference_output is None
                else json_block(case.reference_output, _TAGS)
            ),
            criteria=criteria_block(case.criteria, _TAGS),
            output_1=json_block(first, _TAGS),
            output_2=json_block(second, _TAGS),
        )
        request = GenerationRequest(
            system=system,
            user=user,
            response_schema=VERDICT_SCHEMA,
            temperature=sampling.temperature,
            max_output_tokens=sampling.max_output_tokens,
            seed=sampling.seed,
            metadata={"case_id": case.id, "role": "pairwise-judge"},
        )
        try:
            response, _ = await call_with_retries(
                lambda: judge.generate(request), policy, sleep=sleep, rng=rng
            )
        except ProviderCallError as exc:
            raise EvaluatorError(f"judge call failed: {exc}") from exc
        cost = None if prices is None else prices.cost_usd(judge.name, judge.model, response.usage)
        parsed = parse_output(response.text)
        if parsed.value is None:
            raise EvaluatorError(f"invalid pairwise verdict from judge: {parsed.error}")
        try:
            return PairwiseVerdict.model_validate(parsed.value).winner, (response.usage, cost)
        except ValidationError as exc:
            reason = summarise(validation_messages(exc))
            raise EvaluatorError(f"invalid pairwise verdict from judge: {reason}") from None

    async def compare_one(case: EvalCase) -> PairwiseCase:
        a, b = results_a[case.id], results_b[case.id]
        va = validated_output(registry, case, a.raw_output) if a.status == "ok" else None
        vb = validated_output(registry, case, b.raw_output) if b.status == "ok" else None
        if va is None or vb is None:
            outcome: Outcome = "tie" if va is None and vb is None else ("a" if vb is None else "b")
            return PairwiseCase(case_id=case.id, outcome=outcome, method="validity")
        if canonical_json(va.value) == canonical_json(vb.value):
            return PairwiseCase(case_id=case.id, outcome="tie", method="identical")
        async with semaphore:
            try:
                winner_ab, call_ab = await ask(case, va.value, vb.value)
                winner_ba, call_ba = await ask(case, vb.value, va.value)
            except EvaluatorError as exc:
                return PairwiseCase(case_id=case.id, outcome=None, method="judge", error=str(exc))
        first, second = _AS_A_FIRST[winner_ab], _AS_B_FIRST[winner_ba]
        consistent = first == second
        calls = (call_ab, call_ba)
        usages = [usage for usage, _ in calls if usage is not None]
        return PairwiseCase(
            case_id=case.id,
            outcome=first if consistent else "tie",
            method="judge",
            verdicts=[first, second],
            consistent=consistent,
            judge_usage=sum_usage(usages),
            judge_cost_usd=sum_costs([cost for _, cost in calls]),
        )

    async with asyncio.TaskGroup() as group:
        pending = [group.create_task(compare_one(case)) for case in cases]
    compared = [task.result() for task in pending]

    wins_a = sum(c.outcome == "a" for c in compared)
    wins_b = sum(c.outcome == "b" for c in compared)
    judged = [c for c in compared if c.method == "judge" and c.error is None]
    n_consistent = sum(bool(c.consistent) for c in judged)
    decisive = wins_a + wins_b
    summary = PairwiseSummary(
        run_a=run_a.summary.run_id,
        run_b=run_b.summary.run_id,
        dataset=run_a.summary.dataset,
        judge=TargetConfig(
            provider=judge.name,
            model=judge.model,
            prompt_version=template.version,
            params=dict(judge_params or {}),
        ),
        n_cases=len(compared),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=sum(c.outcome == "tie" for c in compared),
        n_errors=sum(c.error is not None for c in compared),
        n_judged=len(judged),
        n_consistent=n_consistent,
        consistency_rate=n_consistent / len(judged) if judged else None,
        b_win_rate=wins_b / decisive if decisive else None,
        b_win_rate_ci95=wilson_interval(wins_b, decisive),
        judge_usage=sum_usage([c.judge_usage for c in judged if c.judge_usage is not None]),
        judge_cost_usd=sum_costs([c.judge_cost_usd for c in judged]),
    )
    return PairwiseReport(summary=summary, cases=compared)


def mock_pairwise_responder() -> Responder:
    """Offline stand-in for a pairwise judge, for CI and pipeline self-tests.

    It prefers whichever output equals the reference (canonical JSON) and calls
    everything else a tie. Its verdicts say nothing about real output quality.
    """

    def respond(request: GenerationRequest) -> str:
        reference = read_json_block(request.user, "reference_output")
        matches = [
            reference is not None
            and canonical_json(read_json_block(request.user, tag)) == canonical_json(reference)
            for tag in ("output_1", "output_2")
        ]
        winner = {(True, False): "output_1", (False, True): "output_2"}.get(
            (matches[0], matches[1]), "tie"
        )
        return json.dumps({"reasoning": f"mock judge: reference match {matches}", "winner": winner})

    return respond
