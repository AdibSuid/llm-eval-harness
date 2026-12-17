"""Deterministic evaluators: schema validity, task constraints, latency SLO, cost budget."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalharness.dataset import load_dataset
from evalharness.evaluators import CostBudget, LatencySLO, SchemaValidity, TaskConstraints
from evalharness.schemas import EvalCase, EvalResult, Score
from evalharness.tasks import default_registry

pytestmark = pytest.mark.anyio

GOLDEN = load_dataset(Path(__file__).resolve().parents[1] / "datasets" / "secondbrain")
REGISTRY = default_registry()


def result_for(case: EvalCase, raw: str | None = None, **overrides: Any) -> EvalResult:
    fields: dict[str, Any] = {
        "run_id": "run-1",
        "case_id": case.id,
        "status": "ok",
        "raw_output": json.dumps(case.reference_output) if raw is None else raw,
        "latency_ms": 1200.0,
        "cost_usd": 0.002,
    }
    fields.update(overrides)
    return EvalResult(**fields)


def failed(case: EvalCase) -> EvalResult:
    return EvalResult(run_id="run-1", case_id=case.id, status="timeout", error="exceeded 60s")


def scored(score: Score | None) -> Score:
    assert score is not None
    return score


CHECKLIST = GOLDEN.get("pdf-checklist-001")
EMAIL = GOLDEN.get("email-reply-001")
PLAN = GOLDEN.get("daily-plan-001")


class TestSchemaValidity:
    async def test_valid_output_scores_one(self) -> None:
        score = scored(await SchemaValidity(REGISTRY).evaluate(CHECKLIST, result_for(CHECKLIST)))

        assert (score.evaluator, score.value, score.passed) == ("schema-validity", 1.0, True)
        assert score.details == {"fence_stripped": False}

    async def test_fenced_output_is_valid_but_noted(self) -> None:
        raw = f"```json\n{json.dumps(CHECKLIST.reference_output)}\n```"

        score = scored(
            await SchemaValidity(REGISTRY).evaluate(CHECKLIST, result_for(CHECKLIST, raw))
        )

        assert score.value == 1.0
        assert score.details == {"fence_stripped": True}
        assert score.reason is not None
        assert "code fence" in score.reason

    async def test_unparseable_output_scores_zero(self) -> None:
        score = scored(
            await SchemaValidity(REGISTRY).evaluate(CHECKLIST, result_for(CHECKLIST, '{"title":'))
        )

        assert (score.value, score.passed) == (0.0, False)
        assert score.reason is not None
        assert score.reason.startswith("invalid JSON")

    async def test_schema_violation_names_the_field(self) -> None:
        raw = json.dumps({"title": "x", "items": [{"text": "a", "due_date": "8 Jan"}]})

        score = scored(
            await SchemaValidity(REGISTRY).evaluate(CHECKLIST, result_for(CHECKLIST, raw))
        )

        assert score.value == 0.0
        assert score.reason is not None
        assert "items.0.due_date" in score.reason

    async def test_failed_calls_are_not_scored(self) -> None:
        assert await SchemaValidity(REGISTRY).evaluate(CHECKLIST, failed(CHECKLIST)) is None


class TestTaskConstraints:
    async def test_consistent_plan_scores_one(self) -> None:
        score = scored(await TaskConstraints(REGISTRY).evaluate(PLAN, result_for(PLAN)))

        assert (score.evaluator, score.value, score.passed) == ("task-constraints", 1.0, True)
        assert score.details == {"problems": []}

    async def test_plan_violations_are_listed(self) -> None:
        assert PLAN.reference_output is not None
        plan = json.loads(json.dumps(PLAN.reference_output))
        plan["blocks"][1]["end"] = "10:15"  # t1 now gets 60 of 90 minutes

        score = scored(
            await TaskConstraints(REGISTRY).evaluate(PLAN, result_for(PLAN, json.dumps(plan)))
        )

        assert (score.value, score.passed) == (0.0, False)
        assert score.details == {"problems": ["t1: scheduled 60 of 90 minutes"]}

    async def test_checklist_page_beyond_document_fails(self) -> None:
        assert CHECKLIST.reference_output is not None
        out = json.loads(json.dumps(CHECKLIST.reference_output))
        out["items"][0]["source_page"] = 9

        score = scored(
            await TaskConstraints(REGISTRY).evaluate(
                CHECKLIST, result_for(CHECKLIST, json.dumps(out))
            )
        )

        assert score.value == 0.0
        assert score.reason is not None
        assert "page 9" in score.reason

    async def test_tasks_without_constraints_are_not_applicable(self) -> None:
        assert await TaskConstraints(REGISTRY).evaluate(EMAIL, result_for(EMAIL)) is None

    async def test_schema_invalid_output_fails_constraints(self) -> None:
        score = scored(await TaskConstraints(REGISTRY).evaluate(PLAN, result_for(PLAN, "not json")))

        assert score.value == 0.0
        assert score.reason == "output failed schema validation; constraints not checked"

    async def test_failed_calls_are_not_scored(self) -> None:
        assert await TaskConstraints(REGISTRY).evaluate(PLAN, failed(PLAN)) is None


class TestLatencySLO:
    @pytest.mark.parametrize(
        ("latency", "passed"), [(999.0, True), (1000.0, True), (1000.1, False)]
    )
    async def test_pass_at_or_under_threshold(self, latency: float, passed: bool) -> None:
        score = scored(
            await LatencySLO(max_ms=1000).evaluate(EMAIL, result_for(EMAIL, latency_ms=latency))
        )

        assert score.evaluator == "latency-slo"
        assert score.passed is passed
        assert score.value == (1.0 if passed else 0.0)
        assert score.details == {"latency_ms": latency, "slo_ms": 1000.0}

    async def test_missing_latency_is_not_applicable(self) -> None:
        assert (
            await LatencySLO(max_ms=1000).evaluate(EMAIL, result_for(EMAIL, latency_ms=None))
            is None
        )

    def test_rejects_non_positive_threshold(self) -> None:
        with pytest.raises(ValueError, match="max_ms"):
            LatencySLO(max_ms=0)


class TestCostBudget:
    @pytest.mark.parametrize(("cost", "passed"), [(0.001, True), (0.01, True), (0.0101, False)])
    async def test_pass_at_or_under_budget(self, cost: float, passed: bool) -> None:
        score = scored(
            await CostBudget(max_usd=0.01).evaluate(EMAIL, result_for(EMAIL, cost_usd=cost))
        )

        assert score.evaluator == "cost-budget"
        assert score.passed is passed

    async def test_unknown_cost_is_not_applicable(self) -> None:
        assert (
            await CostBudget(max_usd=0.01).evaluate(EMAIL, result_for(EMAIL, cost_usd=None)) is None
        )

    def test_rejects_negative_budget(self) -> None:
        with pytest.raises(ValueError, match="max_usd"):
            CostBudget(max_usd=-1)


@pytest.mark.parametrize("case", list(GOLDEN), ids=lambda c: c.id)
async def test_every_golden_reference_passes_the_deterministic_evaluators(case: EvalCase) -> None:
    result = result_for(case)

    for evaluator in (SchemaValidity(REGISTRY), TaskConstraints(REGISTRY)):
        score = await evaluator.evaluate(case, result)
        assert score is None or score.passed, (evaluator.name, score)


async def test_constraints_score_zero_for_parseable_but_schema_invalid_output() -> None:
    score = scored(
        await TaskConstraints(REGISTRY).evaluate(PLAN, result_for(PLAN, '{"date": "x"}'))
    )

    assert score.value == 0.0
    assert score.reason == "output failed schema validation; constraints not checked"
