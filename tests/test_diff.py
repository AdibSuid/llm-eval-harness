"""Diffing two runs: comparability, metric deltas, per-case changes and paired tests."""

import datetime as dt
from collections.abc import Sequence
from typing import Literal

import pytest

from evalharness.diff import DiffError, RunDiff, diff_runs, mcnemar_exact
from evalharness.runner import LoadedRun, summarize
from evalharness.schemas import DatasetRef, EvalResult, Score, TargetConfig

SHA = "a" * 64
NOW = dt.datetime(2027, 1, 12, tzinfo=dt.UTC)
TARGET = TargetConfig(provider="gemini", model="gemini-4-hydrogen", prompt_version="p1")
JUDGE = TargetConfig(provider="gemini", model="gemini-4-neon", prompt_version="j1")


def score(evaluator: str, passed: bool, value: float | None = None, reason: str = "") -> Score:
    return Score(
        evaluator=evaluator,
        value=(1.0 if passed else 0.0) if value is None else value,
        passed=passed,
        reason=reason or None,
    )


def ok(case_id: str, *scores: Score, latency: float = 100.0, run_id: str = "base") -> EvalResult:
    return EvalResult(
        run_id=run_id,
        case_id=case_id,
        status="ok",
        raw_output="{}",
        latency_ms=latency,
        scores=list(scores),
    )


def failed(
    case_id: str, run_id: str = "base", status: Literal["error", "timeout"] = "error"
) -> EvalResult:
    return EvalResult(run_id=run_id, case_id=case_id, status=status, error="HTTP 500")


def run(
    run_id: str,
    results: Sequence[EvalResult],
    *,
    judge: TargetConfig | None = JUDGE,
    target: TargetConfig = TARGET,
    sha: str = SHA,
    evaluators: Sequence[str] = ("schema-validity", "rubric-judge"),
) -> LoadedRun:
    results = [r.model_copy(update={"run_id": run_id}) for r in results]
    summary = summarize(
        results,
        run_id=run_id,
        created_at=NOW,
        dataset=DatasetRef(name="secondbrain", sha256=sha, n_cases=len(results)),
        target=target,
        judge=judge,
        evaluator_names=evaluators,
    )
    return LoadedRun(summary=summary, results=results)


BASE = [
    ok("c1", score("schema-validity", True), score("rubric-judge", True)),
    ok("c2", score("schema-validity", True), score("rubric-judge", False, 0.5)),
    ok("c3", score("schema-validity", True), score("rubric-judge", True)),
    failed("c4"),
]


class TestComparability:
    def test_identical_runs_have_no_changes_and_zero_deltas(self) -> None:
        diff = diff_runs(run("base", BASE), run("cand", BASE))

        assert diff.changes == []
        assert diff.warnings == []
        assert all(m.delta in (0.0, None) for m in diff.metrics)
        assert (diff.baseline.run_id, diff.candidate.run_id) == ("base", "cand")

    def test_different_dataset_versions_are_refused(self) -> None:
        with pytest.raises(DiffError, match=r"different dataset versions.*regenerate the baseline"):
            diff_runs(run("base", BASE), run("cand", BASE, sha="b" * 64))

    def test_different_case_sets_are_refused(self) -> None:
        with pytest.raises(DiffError, match="cases differ"):
            diff_runs(run("base", BASE), run("cand", BASE[:3]))

    @pytest.mark.parametrize(
        "judge",
        [
            JUDGE.model_copy(update={"model": "gemini-4-carbon"}),
            JUDGE.model_copy(update={"prompt_version": "j2"}),
            None,
        ],
        ids=["model", "prompt", "removed"],
    )
    def test_judge_change_is_refused_unless_allowed(self, judge: TargetConfig | None) -> None:
        base, cand = run("base", BASE), run("cand", BASE, judge=judge)

        with pytest.raises(DiffError, match=r"judge changed.*--allow-judge-change"):
            diff_runs(base, cand)
        diff = diff_runs(base, cand, allow_judge_change=True)
        assert any("judge changed" in w for w in diff.warnings)

    def test_judge_settings_other_than_model_and_prompt_do_not_count_as_a_change(self) -> None:
        retuned = JUDGE.model_copy(update={"params": {"max_attempts": 5}})

        assert diff_runs(run("base", BASE), run("cand", BASE, judge=retuned)).warnings == []

    def test_mock_runs_are_flagged_as_self_tests(self) -> None:
        mock = TargetConfig(provider="mock", model="mock-target")

        diff = diff_runs(run("base", BASE, target=mock), run("cand", BASE, target=mock))

        assert any("pipeline self-test" in w for w in diff.warnings)


class TestMetrics:
    def test_run_level_metrics_and_directions(self) -> None:
        cand = [*BASE[:3], ok("c4", score("schema-validity", True), score("rubric-judge", True))]
        cand[0] = ok("c1", score("schema-validity", True), score("rubric-judge", True), latency=300)

        diff = diff_runs(run("base", BASE), run("cand", cand))

        error_rate = diff.metric("error_rate")
        assert error_rate is not None
        assert (error_rate.baseline, error_rate.candidate, error_rate.better) == (
            0.25,
            0.0,
            "lower",
        )
        assert error_rate.delta == pytest.approx(-0.25)
        p95 = diff.metric("latency_ms_p95")
        assert p95 is not None
        assert (p95.baseline, p95.candidate) == (100.0, 300.0)
        judge_mean = diff.metric("rubric-judge.mean")
        assert judge_mean is not None
        assert judge_mean.better == "higher"
        assert judge_mean.baseline == pytest.approx(2.5 / 3)
        assert judge_mean.candidate == pytest.approx(3.5 / 4)

    def test_metric_names(self) -> None:
        diff = diff_runs(run("base", BASE), run("cand", BASE))

        assert [m.metric for m in diff.metrics] == [
            "error_rate",
            "timeout_rate",
            "new_errors",
            "latency_ms_p50",
            "latency_ms_p95",
            "target_cost_usd",
            "judge_cost_usd",
            "total_cost_usd",
            "schema-validity.mean",
            "schema-validity.pass_rate",
            "schema-validity.regressed",
            "schema-validity.improved",
            "rubric-judge.mean",
            "rubric-judge.pass_rate",
            "rubric-judge.regressed",
            "rubric-judge.improved",
        ]
        assert diff.metric("nope") is None

    def test_evaluator_missing_from_candidate_has_no_candidate_value(self) -> None:
        cand = [r.model_copy(update={"scores": r.scores[:1]}) for r in BASE]

        diff = diff_runs(run("base", BASE), run("cand", cand, evaluators=("schema-validity",)))

        judge_mean = diff.metric("rubric-judge.mean")
        assert judge_mean is not None
        assert (judge_mean.candidate, judge_mean.delta) == (None, None)

    def test_unknown_costs_have_no_delta(self) -> None:
        diff = diff_runs(run("base", BASE), run("cand", BASE))

        cost = diff.metric("total_cost_usd")
        assert cost is not None
        assert (cost.baseline, cost.candidate, cost.delta) == (None, None, None)


class TestCaseChanges:
    def test_pass_fail_flips_score_changes_and_status_changes(self) -> None:
        cand = [
            ok("c1", score("schema-validity", True), score("rubric-judge", False, 0.0, "1 of 3")),
            ok("c2", score("schema-validity", True), score("rubric-judge", False, 0.25, "worse")),
            failed("c3"),
            ok("c4", score("schema-validity", True), score("rubric-judge", True)),
        ]

        diff = diff_runs(run("base", BASE), run("cand", cand))

        assert [(c.case_id, c.kind, c.evaluator) for c in diff.changes] == [
            ("c1", "regressed", "rubric-judge"),
            ("c2", "score_down", "rubric-judge"),
            ("c3", "new_error", None),
            ("c4", "fixed_error", None),
        ]
        c1 = diff.changes[0]
        assert (c1.baseline_value, c1.candidate_value, c1.reason) == (1.0, 0.0, "1 of 3")
        assert diff.changes[2].reason == "HTTP 500"
        new_errors = diff.metric("new_errors")
        regressed = diff.metric("rubric-judge.regressed")
        assert new_errors is not None
        assert regressed is not None
        assert (new_errors.candidate, regressed.candidate) == (1.0, 1.0)

    def test_improvements(self) -> None:
        cand = [
            BASE[0],
            ok("c2", score("schema-validity", True), score("rubric-judge", True)),
            BASE[2],
            BASE[3],
        ]

        diff = diff_runs(run("base", BASE), run("cand", cand))

        assert [(c.case_id, c.kind) for c in diff.changes] == [("c2", "improved")]
        [test] = [t for t in diff.paired_tests if t.evaluator == "rubric-judge"]
        assert (test.regressed, test.improved, test.p_value) == (0, 1, 1.0)

    def test_score_up_without_a_pass_change(self) -> None:
        cand = [
            BASE[0],
            ok("c2", score("schema-validity", True), score("rubric-judge", False, 0.75)),
            *BASE[2:],
        ]

        diff = diff_runs(run("base", BASE), run("cand", cand))

        assert [(c.case_id, c.kind) for c in diff.changes] == [("c2", "score_up")]

    def test_timeouts_count_as_new_errors(self) -> None:
        cand = [failed("c1", status="timeout"), *BASE[1:]]

        diff = diff_runs(run("base", BASE), run("cand", cand))

        assert [(c.case_id, c.kind) for c in diff.changes] == [("c1", "new_error")]


class TestMcNemar:
    @pytest.mark.parametrize(
        ("regressed", "improved", "p"),
        [(5, 0, 0.0625), (6, 0, 0.03125), (3, 3, 1.0), (10, 2, 158 / 4096), (0, 1, 1.0)],
    )
    def test_exact_two_sided_p_value(self, regressed: int, improved: int, p: float) -> None:
        assert mcnemar_exact(regressed, improved) == pytest.approx(p)

    def test_no_discordant_pairs_means_no_test(self) -> None:
        assert mcnemar_exact(0, 0) is None

    def test_paired_tests_per_evaluator(self) -> None:
        diff = diff_runs(run("base", BASE), run("cand", BASE))

        assert [(t.evaluator, t.regressed, t.improved, t.p_value) for t in diff.paired_tests] == [
            ("schema-validity", 0, 0, None),
            ("rubric-judge", 0, 0, None),
        ]


def test_diff_round_trips_through_json() -> None:
    diff = diff_runs(run("base", BASE), run("cand", BASE))

    assert RunDiff.model_validate_json(diff.model_dump_json()) == diff
