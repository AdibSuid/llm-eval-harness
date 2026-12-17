"""Gate rules: thresholds over a run diff, fail-closed on missing data."""

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from evalharness.config import load_config
from evalharness.diff import MetricDelta, RunDiff, RunRef, diff_runs
from evalharness.gate import GateConfig, GateError, GateRule, evaluate_gate, load_gate
from evalharness.runner import load_run, run_from_config
from evalharness.schemas import DatasetRef, TargetConfig

pytestmark = pytest.mark.anyio

REPO = Path(__file__).resolve().parents[1]
REF = RunRef(
    run_id="r",
    created_at=dt.datetime(2027, 1, 1, tzinfo=dt.UTC),
    git_sha=None,
    target=TargetConfig(provider="gemini", model="m"),
    judge=None,
)


def diff_with(*metrics: tuple[str, float | None, float | None]) -> RunDiff:
    deltas = [
        MetricDelta(
            metric=name,
            better="higher",
            baseline=base,
            candidate=cand,
            delta=None if base is None or cand is None else cand - base,
        )
        for name, base, cand in metrics
    ]
    return RunDiff(
        dataset=DatasetRef(name="d", sha256="0" * 64, n_cases=20),
        baseline=REF,
        candidate=REF,
        metrics=deltas,
    )


def gate(**rule: Any) -> GateConfig:
    return GateConfig.model_validate({"rule": [rule]})


def statuses(diff: RunDiff, config: GateConfig) -> list[str]:
    return [check.status for check in evaluate_gate(diff, config).checks]


class TestChecks:
    @pytest.mark.parametrize(("value", "status"), [(0.95, "pass"), (0.9499, "fail")])
    def test_min_is_inclusive(self, value: float, status: str) -> None:
        assert statuses(diff_with(("m", 1.0, value)), gate(metric="m", min=0.95)) == [status]

    @pytest.mark.parametrize(("value", "status"), [(1.0, "pass"), (2.0, "fail")])
    def test_max_is_inclusive(self, value: float, status: str) -> None:
        assert statuses(diff_with(("m", None, value)), gate(metric="m", max=1)) == [status]

    @pytest.mark.parametrize(("cand", "status"), [(0.85, "pass"), (0.84, "fail"), (0.95, "pass")])
    def test_max_drop_tolerates_float_rounding(self, cand: float, status: str) -> None:
        # 0.9 - 0.85 == 0.05000000000000004 in floating point
        assert statuses(diff_with(("m", 0.9, cand)), gate(metric="m", max_drop=0.05)) == [status]

    @pytest.mark.parametrize(("cand", "status"), [(1.1, "pass"), (1.2, "fail")])
    def test_max_increase(self, cand: float, status: str) -> None:
        assert statuses(diff_with(("m", 1.0, cand)), gate(metric="m", max_increase=0.1)) == [status]

    @pytest.mark.parametrize(
        ("base", "cand", "status"),
        [
            (100.0, 125.0, "pass"),
            (100.0, 125.1, "fail"),
            (100.0, 50.0, "pass"),
            (0.0, 0.0, "pass"),
            (0.0, 1.0, "fail"),
        ],
    )
    def test_max_increase_pct(self, base: float, cand: float, status: str) -> None:
        config = gate(metric="m", max_increase_pct=25)

        assert statuses(diff_with(("m", base, cand)), config) == [status]

    def test_each_configured_check_is_reported(self) -> None:
        result = evaluate_gate(diff_with(("m", 0.9, 0.8)), gate(metric="m", min=0.5, max_drop=0.05))

        assert [(c.check, c.status) for c in result.checks] == [
            ("min", "pass"),
            ("max_drop", "fail"),
        ]
        assert result.passed is False
        drop = result.checks[1]
        assert drop.observed == pytest.approx(0.1)
        assert drop.threshold == 0.05
        assert "dropped 0.1" in drop.message

    def test_note_is_carried_into_the_result(self) -> None:
        result = evaluate_gate(diff_with(("m", None, 0.0)), gate(metric="m", max=0, note="why"))

        assert result.checks[0].note == "why"


class TestFailClosed:
    @pytest.mark.parametrize(
        ("base", "cand", "check"),
        [
            (None, None, {"min": 0.5}),
            (0.9, None, {"max_drop": 0.1}),
            (None, 0.9, {"max_increase_pct": 10}),
        ],
    )
    def test_missing_values_fail_by_default(
        self, base: float | None, cand: float | None, check: dict[str, float]
    ) -> None:
        result = evaluate_gate(diff_with(("m", base, cand)), gate(metric="m", **check))

        assert result.passed is False
        assert "allow_missing" in result.checks[0].message

    def test_missing_values_are_skipped_when_allowed(self) -> None:
        result = evaluate_gate(
            diff_with(("cost", None, None)),
            gate(metric="cost", max_increase_pct=20, allow_missing=True),
        )

        assert result.passed is True
        assert result.checks[0].status == "skipped"

    def test_unknown_metric_fails_even_when_missing_values_are_allowed(self) -> None:
        result = evaluate_gate(
            diff_with(("m", 1.0, 1.0)), gate(metric="typo", min=0, allow_missing=True)
        )

        assert result.passed is False
        assert "unknown metric 'typo'" in result.checks[0].message
        assert "m" in result.checks[0].message

    def test_all_checks_must_pass(self) -> None:
        config = GateConfig.model_validate(
            {"rule": [{"metric": "a", "min": 0.5}, {"metric": "b", "max": 0.0}]}
        )

        result = evaluate_gate(diff_with(("a", None, 1.0), ("b", None, 1.0)), config)

        assert [c.status for c in result.checks] == ["pass", "fail"]
        assert result.passed is False


class TestConfig:
    def test_rule_needs_at_least_one_check(self) -> None:
        with pytest.raises(ValueError, match="at least one of"):
            GateRule(metric="m")

    def test_negative_tolerances_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_drop"):
            GateRule(metric="m", max_drop=-0.1)

    def test_load_gate(self, tmp_path: Path) -> None:
        path = tmp_path / "gate.toml"
        path.write_text('[[rule]]\nmetric = "error_rate"\nmax = 0\n')

        assert load_gate(path).rules == [GateRule(metric="error_rate", max=0)]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[[rule]\n", "invalid TOML"),
            ('[[rule]]\nmetric = "m"\nmaxx = 1\n', "maxx"),
            ("", "rule"),
        ],
    )
    def test_invalid_gate_files(self, tmp_path: Path, text: str, message: str) -> None:
        path = tmp_path / "gate.toml"
        path.write_text(text)

        with pytest.raises(GateError, match=message) as info:
            load_gate(path)
        assert str(path) in str(info.value)

    def test_missing_gate_file(self, tmp_path: Path) -> None:
        with pytest.raises(GateError, match="cannot read"):
            load_gate(tmp_path / "absent.toml")


class TestShippedGates:
    async def mock_diff(self, tmp_path: Path, mode: str) -> RunDiff:
        config = load_config(REPO / "configs" / "secondbrain.mock.toml")
        base = await run_from_config(config, env={}, token="base", out_dir=tmp_path / "base")
        cand = await run_from_config(
            config.with_target_overrides(mock_mode=mode),
            env={},
            token="cand",
            out_dir=tmp_path / mode,
        )
        return diff_runs(load_run(base.run_dir), load_run(cand.run_dir))

    async def test_mock_gate_passes_an_unchanged_pipeline(self, tmp_path: Path) -> None:
        result = evaluate_gate(
            await self.mock_diff(tmp_path, "reference"),
            load_gate(REPO / "configs" / "gate.mock.toml"),
        )

        assert result.passed, [c.message for c in result.checks if c.status != "pass"]

    async def test_mock_gate_fails_a_degraded_pipeline(self, tmp_path: Path) -> None:
        result = evaluate_gate(
            await self.mock_diff(tmp_path, "degraded"),
            load_gate(REPO / "configs" / "gate.mock.toml"),
        )

        assert result.passed is False
        failed = {c.metric for c in result.checks if c.status == "fail"}
        assert {"schema-validity.pass_rate", "rubric-judge.mean"} <= failed

    @pytest.mark.parametrize("name", ["gate.mock.toml", "gate.gemini.toml", "gate.groq.toml"])
    async def test_shipped_gates_only_name_real_metrics(self, tmp_path: Path, name: str) -> None:
        diff = await self.mock_diff(tmp_path, "reference")
        known = {m.metric for m in diff.metrics}

        rules = load_gate(REPO / "configs" / name).rules

        assert rules
        assert {r.metric for r in rules} <= known


def test_groq_gate_passes_the_a_a_pair_it_was_calibrated_on() -> None:
    """Two live runs of one unchanged config: their differences are noise, not regressions."""
    first = load_run(REPO / "benchmarks" / "secondbrain-groq")
    second = load_run(REPO / "benchmarks" / "secondbrain-groq-aa")
    assert first.summary.run_id != second.summary.run_id
    assert first.summary.git_sha == second.summary.git_sha
    assert first.summary.target == second.summary.target
    assert first.summary.judge == second.summary.judge

    result = evaluate_gate(diff_runs(first, second), load_gate(REPO / "configs" / "gate.groq.toml"))

    assert result.passed, [c for c in result.checks if c.status == "fail"]
