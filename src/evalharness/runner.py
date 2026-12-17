"""Run a dataset against a target model, score every result and record the run.

Guarantees:
- Results come back in dataset order, whatever order the calls finish in.
- At most ``concurrency`` cases are in flight (target and judge calls included).
- Each case has a deadline covering all of its retries; a slow case becomes a
  ``timeout`` result instead of stalling the run.
- Provider failures become ``error``/``timeout`` results; evaluator failures go to
  ``evaluator_errors``. Anything else is a bug and aborts the run loudly.
- Artifacts are written atomically, ``summary.json`` last, so a run directory with
  a summary is complete. Secrets are never written: configs hold env var names only.
"""

import asyncio
import contextlib
import json
import math
import random
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from evalharness import __version__
from evalharness.config import LoadedConfig, RunConfig, build_judge, build_target
from evalharness.dataset import load_dataset
from evalharness.evaluators import (
    CostBudget,
    Evaluator,
    EvaluatorError,
    LatencySLO,
    RubricJudge,
    SchemaValidity,
    TaskConstraints,
)
from evalharness.evaluators._output import validated_output
from evalharness.jsonutil import inline_schema_refs
from evalharness.pricing import PriceTable
from evalharness.prompts import PromptError, PromptTemplate, load_prompt_dir, prompt_set_version
from evalharness.providers.base import (
    GenerationRequest,
    Provider,
    ProviderTimeoutError,
)
from evalharness.providers.retry import ProviderCallError, RetryPolicy, Sleep, call_with_retries
from evalharness.schemas import (
    DatasetRef,
    EvalCase,
    EvalResult,
    EvaluatorAggregate,
    RunSummary,
    Score,
    StatusCounts,
    TargetConfig,
    TokenUsage,
)
from evalharness.tasks import TaskRegistry, default_registry

TARGET_PLACEHOLDERS = frozenset({"input_json", "output_schema"})


@dataclass(frozen=True, slots=True)
class SamplingParams:
    temperature: float | None = None
    max_output_tokens: int | None = None
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class LoadedRun:
    summary: RunSummary
    results: list[EvalResult]


@dataclass(frozen=True, slots=True)
class RunArtifacts:
    run_dir: Path
    results: list[EvalResult]
    summary: RunSummary


def new_run_id(now: datetime, token: str) -> str:
    """Sortable and collision-resistant: UTC timestamp plus a random token."""
    return f"{now.astimezone(UTC):%Y%m%dT%H%M%SZ}-{token}"


def nearest_rank(sorted_values: Sequence[float], pct: int) -> float | None:
    """Nearest-rank percentile: always an observed value, no interpolation."""
    if not sorted_values:
        return None
    rank = max(1, (pct * len(sorted_values) + 99) // 100)
    return sorted_values[rank - 1]


def _check_prompts(prompts: Mapping[str, PromptTemplate], tasks: set[str]) -> None:
    for task in sorted(tasks):
        if task not in prompts:
            raise PromptError(f"no prompt for task {task!r}")
        if unknown := sorted(prompts[task].placeholders - TARGET_PLACEHOLDERS):
            raise PromptError(
                f"prompt {prompts[task].name!r} uses unknown placeholder(s) {unknown}; "
                f"available: {sorted(TARGET_PLACEHOLDERS)}"
            )


async def run_cases(
    cases: Sequence[EvalCase],
    *,
    run_id: str,
    registry: TaskRegistry,
    provider: Provider,
    prompts: Mapping[str, PromptTemplate],
    evaluators: Sequence[Evaluator],
    prices: PriceTable,
    sampling: SamplingParams,
    retry: RetryPolicy,
    concurrency: int,
    case_timeout_s: float,
    sleep: Sleep = asyncio.sleep,
    rng: random.Random | None = None,
) -> list[EvalResult]:
    tasks = {case.task for case in cases}
    _check_prompts(prompts, tasks)
    schemas = {
        task: inline_schema_refs(registry.get(task).output_model.model_json_schema())
        for task in tasks
    }
    semaphore = asyncio.Semaphore(concurrency)

    def request_for(case: EvalCase) -> GenerationRequest:
        template = prompts[case.task]
        values = {
            # "</" -> "<\/" keeps the JSON identical and stops input closing its tag early.
            "input_json": json.dumps(case.input, indent=2, ensure_ascii=False).replace(
                "</", "<\\/"
            ),
            "output_schema": json.dumps(schemas[case.task], ensure_ascii=False),
        }
        system, user = template.render(
            **{k: v for k, v in values.items() if k in template.placeholders}
        )
        return GenerationRequest(
            system=system,
            user=user,
            response_schema=schemas[case.task],
            temperature=sampling.temperature,
            max_output_tokens=sampling.max_output_tokens,
            seed=sampling.seed,
            metadata={"case_id": case.id, "role": "target"},
        )

    async def call(case: EvalCase) -> dict[str, Any]:
        request = request_for(case)
        attempts = 0

        def seen(attempt: int) -> None:
            nonlocal attempts
            attempts = attempt

        try:
            async with asyncio.timeout(case_timeout_s):
                response, attempts = await call_with_retries(
                    lambda: provider.generate(request),
                    retry,
                    sleep=sleep,
                    rng=rng,
                    on_attempt=seen,
                )
        except TimeoutError:
            return {
                "status": "timeout",
                "error": f"case deadline of {case_timeout_s:g}s exceeded",
                "attempts": max(attempts, 1),
            }
        except ProviderCallError as exc:
            status = "timeout" if isinstance(exc.cause, ProviderTimeoutError) else "error"
            return {"status": status, "error": str(exc), "attempts": exc.attempts}
        valid = validated_output(registry, case, response.text)
        return {
            "status": "ok",
            "raw_output": response.text,
            "output": None if valid is None else valid.value,
            "latency_ms": response.latency_ms,
            "usage": response.usage,
            "cost_usd": prices.cost_usd(provider.name, provider.model, response.usage),
            "attempts": attempts,
        }

    async def run_one(case: EvalCase) -> EvalResult:
        async with semaphore:
            fields = {"run_id": run_id, "case_id": case.id, **await call(case)}
            unscored = EvalResult(**fields)
            scores: list[Score] = []
            errors: dict[str, str] = {}
            for evaluator in evaluators:
                try:
                    score = await evaluator.evaluate(case, unscored)
                except EvaluatorError as exc:
                    errors[evaluator.name] = str(exc)
                    continue
                if score is not None:
                    scores.append(score)
            return EvalResult(**fields, scores=scores, evaluator_errors=errors)

    async with asyncio.TaskGroup() as group:
        pending = [group.create_task(run_one(case)) for case in cases]
    return [task.result() for task in pending]


def summarize(
    results: Sequence[EvalResult],
    *,
    run_id: str,
    created_at: datetime,
    dataset: DatasetRef,
    target: TargetConfig,
    evaluator_names: Sequence[str],
    judge: TargetConfig | None = None,
    git_sha: str | None = None,
) -> RunSummary:
    ok = [r for r in results if r.status == "ok"]
    latencies = sorted(r.latency_ms for r in ok if r.latency_ms is not None)
    target_cost = _sum_costs([r.cost_usd for r in ok]) if ok else None
    # Model-based evaluator scores (the judge) carry their own usage.
    model_scores = [s for r in results for s in r.scores if s.usage is not None]
    judge_cost = None if judge is None else _sum_costs([s.cost_usd for s in model_scores])
    if target_cost is None or (judge is not None and judge_cost is None):
        total_cost = None
    else:
        total_cost = target_cost + (judge_cost or 0.0)
    return RunSummary(
        run_id=run_id,
        created_at=created_at,
        harness_version=__version__,
        git_sha=git_sha,
        dataset=dataset,
        target=target,
        judge=judge,
        counts=StatusCounts(
            ok=len(ok),
            error=sum(r.status == "error" for r in results),
            timeout=sum(r.status == "timeout" for r in results),
        ),
        latency_ms_p50=nearest_rank(latencies, 50),
        latency_ms_p95=nearest_rank(latencies, 95),
        target_usage=_sum_usage([r.usage for r in results if r.usage is not None]),
        target_cost_usd=target_cost,
        judge_usage=_sum_usage([s.usage for s in model_scores if s.usage is not None]),
        judge_cost_usd=judge_cost,
        total_cost_usd=total_cost,
        aggregates=[_aggregate(name, results) for name in evaluator_names],
    )


def _sum_usage(usages: Sequence[TokenUsage]) -> TokenUsage | None:
    if not usages:
        return None
    return TokenUsage(
        input_tokens=sum(u.input_tokens for u in usages),
        output_tokens=sum(u.output_tokens for u in usages),
        source="estimated" if any(u.source == "estimated" for u in usages) else "provider",
    )


def _sum_costs(costs: Sequence[float | None]) -> float | None:
    """Sum of known costs; None if any is unknown (a partial sum would understate silently)."""
    known = [c for c in costs if c is not None]
    return math.fsum(known) if len(known) == len(costs) else None


def _aggregate(name: str, results: Sequence[EvalResult]) -> EvaluatorAggregate:
    scores = [s for r in results for s in r.scores if s.evaluator == name]
    verdicts = [s.passed for s in scores if s.passed is not None]
    model_scores = [s for s in scores if s.usage is not None]
    return EvaluatorAggregate(
        evaluator=name,
        n_scored=len(scores),
        n_errors=sum(name in r.evaluator_errors for r in results),
        mean=sum(s.value for s in scores) / len(scores) if scores else None,
        pass_rate=sum(verdicts) / len(verdicts) if verdicts else None,
        usage=_sum_usage([s.usage for s in model_scores if s.usage is not None]),
        cost_usd=_sum_costs([s.cost_usd for s in model_scores]) if model_scores else None,
    )


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_run(
    out_dir: Path,
    results: Sequence[EvalResult],
    summary: RunSummary,
    config: Mapping[str, Any],
) -> Path:
    run_dir = out_dir / summary.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write(run_dir / "results.jsonl", "".join(r.model_dump_json() + "\n" for r in results))
    _atomic_write(run_dir / "config.json", json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    _atomic_write(run_dir / "summary.json", summary.model_dump_json(indent=2) + "\n")
    return run_dir


def _evaluators(
    config: RunConfig, registry: TaskRegistry, judge: RubricJudge | None
) -> list[Evaluator]:
    chosen = config.evaluators
    evaluators: list[Evaluator] = []
    if chosen.schema_validity:
        evaluators.append(SchemaValidity(registry))
    if chosen.task_constraints:
        evaluators.append(TaskConstraints(registry))
    if chosen.latency_slo_ms is not None:
        evaluators.append(LatencySLO(max_ms=chosen.latency_slo_ms))
    if chosen.cost_budget_usd is not None:
        evaluators.append(CostBudget(max_usd=chosen.cost_budget_usd))
    if judge is not None:
        evaluators.append(judge)
    return evaluators


async def run_from_config(
    loaded: LoadedConfig,
    *,
    env: Mapping[str, str],
    now: datetime | None = None,
    token: str | None = None,
    git_sha: str | None = None,
    registry: TaskRegistry | None = None,
    prices: PriceTable | None = None,
    http_client: httpx.AsyncClient | None = None,
    out_dir: Path | None = None,
) -> RunArtifacts:
    """Load everything a config names, run it, and write ``<out_dir>/<run_id>/``."""
    registry = registry or default_registry()
    prices = prices or PriceTable.default()
    created_at = now or datetime.now(UTC)
    run_id = new_run_id(created_at, token or secrets.token_hex(3))
    config = loaded.config
    dataset = load_dataset(loaded.dataset_path, registry=registry)
    prompts = load_prompt_dir(loaded.prompts_dir, dataset.tasks)

    async with contextlib.AsyncExitStack() as stack:
        target = build_target(config.target, env=env, dataset=dataset, http_client=http_client)
        stack.push_async_callback(target.aclose)
        rubric: RubricJudge | None = None
        judge_config: TargetConfig | None = None
        if config.judge is not None and config.evaluators.rubric_judge:
            judge_provider = build_judge(config.judge, env=env, http_client=http_client)
            stack.push_async_callback(judge_provider.aclose)
            rubric = RubricJudge(
                judge_provider,
                registry,
                retry=config.judge.retry.policy(),
                temperature=config.judge.temperature,
                max_output_tokens=config.judge.max_output_tokens,
                seed=config.judge.seed,
                prices=prices,
            )
            judge_config = TargetConfig(
                provider=judge_provider.name,
                model=config.judge.model,
                prompt_version=rubric.config.prompt_version,
                params=config.judge.params(),
            )
        evaluators = _evaluators(config, registry, rubric)
        results = await run_cases(
            dataset.cases,
            run_id=run_id,
            registry=registry,
            provider=target,
            prompts=prompts,
            evaluators=evaluators,
            prices=prices,
            sampling=SamplingParams(
                temperature=config.target.temperature,
                max_output_tokens=config.target.max_output_tokens,
                seed=config.target.seed,
            ),
            retry=config.target.retry.policy(),
            concurrency=config.run.concurrency,
            case_timeout_s=config.run.case_timeout_s,
        )

    summary = summarize(
        results,
        run_id=run_id,
        created_at=created_at,
        dataset=dataset.ref(),
        target=TargetConfig(
            provider=target.name,
            model=config.target.model,
            prompt_version=prompt_set_version(prompts),
            params=config.target.params(),
        ),
        judge=judge_config,
        git_sha=git_sha,
        evaluator_names=[e.name for e in evaluators],
    )
    run_dir = write_run(out_dir or loaded.out_dir, results, summary, config.model_dump(mode="json"))
    return RunArtifacts(run_dir, results, summary)


def load_run(run_dir: Path) -> LoadedRun:
    """Read a run written by :func:`write_run`. A run without ``summary.json`` is incomplete."""
    summary = RunSummary.model_validate_json((run_dir / "summary.json").read_text(encoding="utf-8"))
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    results = [EvalResult.model_validate_json(line) for line in lines if line.strip()]
    if foreign := sorted({r.run_id for r in results} - {summary.run_id}):
        raise ValueError(f"{run_dir}: results.jsonl holds results from other runs: {foreign}")
    return LoadedRun(summary=summary, results=results)
