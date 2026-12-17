"""Contract tests for the core harness schemas (EvalCase, EvalResult, RunSummary)."""

import math
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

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

SHA = "a" * 64


def case_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "pdf-checklist-001",
        "task": "pdf_checklist_extraction",
        "input": {"document_title": "SOP", "pages": ["1. Do it."]},
        "reference_output": {"title": "SOP", "items": [{"text": "Do it"}]},
        "criteria": ["Extracts the single numbered action"],
        "tags": ["baseline"],
        "provenance": "synthetic",
    }
    payload.update(overrides)
    return payload


def summary_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": "20270112T091500Z-a1b2c3",
        "created_at": datetime(2027, 1, 12, 9, 15, tzinfo=UTC),
        "harness_version": "0.1.0",
        "git_sha": "51c9c3f",
        "dataset": DatasetRef(name="secondbrain", sha256=SHA, n_cases=3),
        "target": TargetConfig(provider="mock", model="echo-reference"),
        "counts": StatusCounts(ok=2, error=1, timeout=0),
        "latency_ms_p50": 120.0,
        "latency_ms_p95": 480.5,
        "target_usage": TokenUsage(input_tokens=900, output_tokens=300),
        "target_cost_usd": 0.0012,
        "total_cost_usd": 0.0012,
        "aggregates": [
            EvaluatorAggregate(evaluator="schema-validity", n_scored=3, mean=0.67, pass_rate=0.67)
        ],
    }
    payload.update(overrides)
    return payload


class TestEvalCase:
    def test_accepts_a_well_formed_case(self) -> None:
        case = EvalCase.model_validate(case_payload())

        assert case.id == "pdf-checklist-001"
        assert case.provenance == "synthetic"
        assert case.reference_output == {"title": "SOP", "items": [{"text": "Do it"}]}

    def test_reference_output_criteria_tags_and_description_are_optional(self) -> None:
        payload = case_payload()
        for key in ("reference_output", "criteria", "tags"):
            del payload[key]

        case = EvalCase.model_validate(payload)

        assert case.reference_output is None
        assert case.criteria == []
        assert case.tags == []
        assert case.description is None

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            EvalCase.model_validate(case_payload(expected={"title": "typo of reference_output"}))

    def test_provenance_is_required(self) -> None:
        payload = case_payload()
        del payload["provenance"]

        with pytest.raises(ValidationError, match="provenance"):
            EvalCase.model_validate(payload)

    def test_rejects_unknown_provenance(self) -> None:
        with pytest.raises(ValidationError, match="provenance"):
            EvalCase.model_validate(case_payload(provenance="scraped"))

    @pytest.mark.parametrize(
        "bad_id",
        ["", "Has-Upper", "-leading-dash", "has space", "trailing-newline\n", "x" * 129],
    )
    def test_rejects_malformed_ids(self, bad_id: str) -> None:
        with pytest.raises(ValidationError, match="id"):
            EvalCase.model_validate(case_payload(id=bad_id))

    @pytest.mark.parametrize("bad_task", ["", "PDF", "pdf-checklist", "1task"])
    def test_rejects_malformed_task_names(self, bad_task: str) -> None:
        with pytest.raises(ValidationError, match="task"):
            EvalCase.model_validate(case_payload(task=bad_task))

    def test_rejects_duplicate_tags(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            EvalCase.model_validate(case_payload(tags=["edge-case", "edge-case"]))

    def test_rejects_blank_criteria(self) -> None:
        with pytest.raises(ValidationError, match="blank"):
            EvalCase.model_validate(case_payload(criteria=["   "]))

    def test_is_immutable(self) -> None:
        case = EvalCase.model_validate(case_payload())

        with pytest.raises(ValidationError, match="frozen"):
            case.id = "something-else"  # type: ignore[misc]  # runtime guard under test


class TestScore:
    @pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
    def test_accepts_values_in_unit_interval(self, value: float) -> None:
        assert Score(evaluator="judge", value=value).value == value

    @pytest.mark.parametrize("value", [-0.01, 1.01, math.nan, math.inf])
    def test_rejects_values_outside_unit_interval_or_non_finite(self, value: float) -> None:
        with pytest.raises(ValidationError):
            Score(evaluator="judge", value=value)

    def test_is_strict_about_booleans(self) -> None:
        # Lax pydantic would coerce "yes" -> True; harness artifacts must not.
        with pytest.raises(ValidationError, match="passed"):
            Score.model_validate({"evaluator": "judge", "value": 1.0, "passed": "yes"})


class TestTokenUsage:
    def test_total_tokens_is_derived(self) -> None:
        assert TokenUsage(input_tokens=10, output_tokens=5).total_tokens == 15

    def test_total_tokens_is_not_serialized(self) -> None:
        # A serialized field would break re-loading under extra="forbid".
        dumped = TokenUsage(input_tokens=10, output_tokens=5).model_dump()
        assert "total_tokens" not in dumped
        assert TokenUsage.model_validate(dumped).total_tokens == 15

    def test_rejects_negative_counts(self) -> None:
        with pytest.raises(ValidationError):
            TokenUsage(input_tokens=-1, output_tokens=0)


class TestEvalResult:
    def test_accepts_successful_result(self) -> None:
        result = EvalResult(
            run_id="run-1",
            case_id="pdf-checklist-001",
            status="ok",
            raw_output='{"title": "SOP", "items": []}',
            output={"title": "SOP", "items": []},
            latency_ms=812.4,
            usage=TokenUsage(input_tokens=300, output_tokens=40),
            cost_usd=0.0001,
            scores=[Score(evaluator="schema-validity", value=1.0, passed=True)],
        )

        assert result.attempts == 1
        assert result.error is None

    def test_ok_result_must_not_carry_an_error(self) -> None:
        with pytest.raises(ValidationError, match="error must be null"):
            EvalResult(run_id="run-1", case_id="c1", status="ok", error="boom")

    @pytest.mark.parametrize("status", ["error", "timeout"])
    @pytest.mark.parametrize("error", [None, "", "   "])
    def test_failed_result_requires_an_error_message(self, status: str, error: str | None) -> None:
        with pytest.raises(ValidationError, match="error message is required"):
            EvalResult.model_validate(
                {"run_id": "run-1", "case_id": "c1", "status": status, "error": error}
            )

    def test_accepts_timeout_with_message(self) -> None:
        result = EvalResult(
            run_id="run-1", case_id="c1", status="timeout", error="exceeded 30s", attempts=3
        )

        assert result.status == "timeout"
        assert result.attempts == 3

    def test_rejects_duplicate_evaluator_scores(self) -> None:
        with pytest.raises(ValidationError, match="duplicate evaluator"):
            EvalResult(
                run_id="run-1",
                case_id="c1",
                status="ok",
                scores=[Score(evaluator="judge", value=1.0), Score(evaluator="judge", value=0.0)],
            )

    @pytest.mark.parametrize("latency", [-1.0, math.inf, math.nan])
    def test_rejects_invalid_latency(self, latency: float) -> None:
        with pytest.raises(ValidationError, match="latency_ms"):
            EvalResult(run_id="run-1", case_id="c1", status="ok", latency_ms=latency)

    def test_rejects_zero_attempts(self) -> None:
        with pytest.raises(ValidationError, match="attempts"):
            EvalResult(run_id="run-1", case_id="c1", status="ok", attempts=0)


class TestRunSummary:
    def test_round_trips_through_json(self) -> None:
        summary = RunSummary.model_validate(summary_payload())

        restored = RunSummary.model_validate_json(summary.model_dump_json())

        assert restored == summary

    def test_rejects_naive_created_at(self) -> None:
        with pytest.raises(ValidationError, match="created_at"):
            RunSummary.model_validate(summary_payload(created_at=datetime(2027, 1, 12, 9, 15)))

    def test_normalises_created_at_to_utc(self) -> None:
        myt = timezone(timedelta(hours=8))
        local = datetime(2027, 1, 12, 17, 15, tzinfo=myt)

        summary = RunSummary.model_validate(summary_payload(created_at=local))

        assert summary.created_at.utcoffset() == timedelta(0)
        assert summary.created_at == local

    def test_status_counts_must_cover_every_case(self) -> None:
        with pytest.raises(ValidationError, match=r"must equal dataset\.n_cases"):
            RunSummary.model_validate(summary_payload(counts=StatusCounts(ok=1)))

    def test_rejects_duplicate_aggregates(self) -> None:
        agg = EvaluatorAggregate(evaluator="judge", n_scored=1, mean=1.0)

        with pytest.raises(ValidationError, match="duplicate evaluator"):
            RunSummary.model_validate(summary_payload(aggregates=[agg, agg]))

    def test_aggregate_cannot_score_more_cases_than_dataset(self) -> None:
        agg = EvaluatorAggregate(evaluator="judge", n_scored=4, mean=1.0)

        with pytest.raises(ValidationError, match="n_scored"):
            RunSummary.model_validate(summary_payload(aggregates=[agg]))

    def test_rejects_p50_above_p95(self) -> None:
        with pytest.raises(ValidationError, match="p50"):
            RunSummary.model_validate(summary_payload(latency_ms_p50=500.0, latency_ms_p95=100.0))

    @pytest.mark.parametrize("version", [1, 3])
    def test_rejects_unsupported_schema_version(self, version: int) -> None:
        with pytest.raises(ValidationError, match="schema_version"):
            RunSummary.model_validate(summary_payload(schema_version=version))

    @pytest.mark.parametrize("sha", ["xyz1234", "abc", "A" * 7])
    def test_rejects_malformed_git_sha(self, sha: str) -> None:
        with pytest.raises(ValidationError, match="git_sha"):
            RunSummary.model_validate(summary_payload(git_sha=sha))


class TestEvaluatorAggregate:
    def test_unscored_aggregate_has_no_mean(self) -> None:
        with pytest.raises(ValidationError, match="must be null when n_scored is 0"):
            EvaluatorAggregate(evaluator="judge", n_scored=0, mean=0.5)

    def test_scored_aggregate_requires_mean(self) -> None:
        with pytest.raises(ValidationError, match="mean is required"):
            EvaluatorAggregate(evaluator="judge", n_scored=2)

    def test_accepts_unscored_aggregate(self) -> None:
        agg = EvaluatorAggregate(evaluator="judge", n_scored=0)

        assert agg.mean is None
        assert agg.pass_rate is None


class TestDatasetRef:
    def test_rejects_non_hex_sha256(self) -> None:
        with pytest.raises(ValidationError, match="sha256"):
            DatasetRef(name="d", sha256="z" * 64, n_cases=1)


class TestM2AdditiveFields:
    """Optional fields added in M2. All default so M1-era payloads still load."""

    def test_token_usage_source_defaults_to_provider(self) -> None:
        assert TokenUsage(input_tokens=1, output_tokens=1).source == "provider"

    def test_token_usage_accepts_estimated_source(self) -> None:
        usage = TokenUsage(input_tokens=1, output_tokens=1, source="estimated")

        assert usage.source == "estimated"

    def test_token_usage_rejects_unknown_source(self) -> None:
        with pytest.raises(ValidationError, match="source"):
            TokenUsage.model_validate({"input_tokens": 1, "output_tokens": 1, "source": "guess"})

    def test_score_details_default_empty_and_hold_json(self) -> None:
        assert Score(evaluator="judge", value=1.0).details == {}
        score = Score(evaluator="judge", value=0.5, details={"verdicts": [{"id": 1, "ok": True}]})
        assert score.details["verdicts"] == [{"id": 1, "ok": True}]

    def test_result_records_evaluator_errors(self) -> None:
        result = EvalResult(
            run_id="run-1",
            case_id="c1",
            status="ok",
            evaluator_errors={"rubric-judge": "judge returned invalid JSON"},
        )

        assert result.evaluator_errors == {"rubric-judge": "judge returned invalid JSON"}

    def test_result_rejects_evaluator_with_both_score_and_error(self) -> None:
        with pytest.raises(ValidationError, match="both a score and an error"):
            EvalResult(
                run_id="run-1",
                case_id="c1",
                status="ok",
                scores=[Score(evaluator="rubric-judge", value=1.0)],
                evaluator_errors={"rubric-judge": "boom"},
            )

    def test_aggregate_n_errors_defaults_to_zero(self) -> None:
        assert EvaluatorAggregate(evaluator="judge", n_scored=0).n_errors == 0

    def test_summary_rejects_more_scored_plus_errored_than_cases(self) -> None:
        agg = EvaluatorAggregate(evaluator="judge", n_scored=2, n_errors=2, mean=1.0)

        with pytest.raises(ValidationError, match="n_errors"):
            RunSummary.model_validate(summary_payload(aggregates=[agg]))

    def test_summary_judge_round_trips(self) -> None:
        judge = TargetConfig(provider="gemini", model="gemini-4-neon", prompt_version="abc123")
        summary = RunSummary.model_validate(summary_payload(judge=judge, judge_cost_usd=0.0))

        restored = RunSummary.model_validate_json(summary.model_dump_json())

        assert restored.judge == judge


class TestSchemaV2Costs:
    """schema_version 2: target, judge and total cost are reported separately."""

    def test_v1_summaries_are_rejected_rather_than_misread(self) -> None:
        v1 = summary_payload(schema_version=1)
        del v1["target_usage"], v1["target_cost_usd"]
        v1["total_usage"] = TokenUsage(input_tokens=900, output_tokens=300)

        with pytest.raises(ValidationError, match="schema_version"):
            RunSummary.model_validate(v1)

    def test_score_carries_the_usage_and_cost_of_producing_it(self) -> None:
        usage = TokenUsage(input_tokens=10, output_tokens=2)

        score = Score(evaluator="rubric-judge", value=1.0, usage=usage, cost_usd=0.001)

        assert (score.usage, score.cost_usd) == (usage, 0.001)
        assert Score(evaluator="schema-validity", value=1.0).usage is None

    @pytest.mark.parametrize("model", [Score, EvaluatorAggregate])
    def test_cost_requires_usage(self, model: type[Score] | type[EvaluatorAggregate]) -> None:
        fields: dict[str, Any] = {"evaluator": "judge", "cost_usd": 0.5}
        fields.update({"value": 1.0} if model is Score else {"n_scored": 1, "mean": 1.0})

        with pytest.raises(ValidationError, match="cost_usd needs usage"):
            model.model_validate(fields)

    def test_total_is_target_plus_judge(self) -> None:
        judge = TargetConfig(provider="gemini", model="gemini-4-neon")

        summary = RunSummary.model_validate(
            summary_payload(judge=judge, judge_cost_usd=0.003, total_cost_usd=0.0042)
        )

        assert summary.total_cost_usd == pytest.approx(0.0042)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"total_cost_usd": 0.5},
            {"target_cost_usd": None},
            {"judge": TargetConfig(provider="mock", model="j"), "judge_cost_usd": None},
            {"judge_cost_usd": 0.001},
        ],
        ids=[
            "wrong-sum",
            "total-without-target",
            "total-without-judge-cost",
            "judge-cost-no-judge",
        ],
    )
    def test_inconsistent_costs_are_rejected(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="cost"):
            RunSummary.model_validate(summary_payload(**overrides))

    def test_unknown_total_is_allowed(self) -> None:
        summary = RunSummary.model_validate(
            summary_payload(target_cost_usd=None, total_cost_usd=None)
        )

        assert summary.total_cost_usd is None
