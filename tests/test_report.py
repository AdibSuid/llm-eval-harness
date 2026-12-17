"""Markdown and JSON rendering of run diffs and gate results."""

import json

import pytest

from evalharness.diff import RunDiff, diff_runs
from evalharness.gate import GateConfig, GateResult, evaluate_gate
from evalharness.report import render_markdown, report_json
from evalharness.runner import LoadedRun
from evalharness.schemas import TargetConfig
from tests.test_diff import BASE, failed, ok, run, score

MOCK = TargetConfig(provider="mock", model="mock-target")


def gate(*rules: dict[str, object]) -> GateConfig:
    return GateConfig.model_validate({"rule": list(rules)})


def regressed_run() -> LoadedRun:
    return run(
        "cand",
        [
            ok(
                "c1",
                score("schema-validity", True),
                score("rubric-judge", False, 0.0, "missed | the PO\nnumber"),
            ),
            BASE[1],
            failed("c3"),
            failed("c4"),
        ],
    )


def priced(loaded: LoadedRun, target: float, judge: float) -> LoadedRun:
    summary = loaded.summary.model_copy(
        update={
            "target_cost_usd": target,
            "judge_cost_usd": judge,
            "total_cost_usd": target + judge,
        }
    )
    return LoadedRun(summary=summary, results=loaded.results)


class TestHeadline:
    def test_without_a_gate_it_is_a_report(self) -> None:
        text = render_markdown(diff_runs(run("base", BASE), run("cand", BASE)))

        assert text.startswith("# Eval diff: REPORT (no gate applied)\n")
        assert "## Gate" not in text

    def test_gate_pass_and_fail(self) -> None:
        diff = diff_runs(run("base", BASE), regressed_run())

        passing = evaluate_gate(diff, gate({"metric": "error_rate", "max": 1}))
        failing = evaluate_gate(
            diff, gate({"metric": "rubric-judge.regressed", "max": 0, "note": "no flips"})
        )

        assert render_markdown(diff, passing).startswith("# Eval diff: PASS\n")
        text = render_markdown(diff, failing)
        assert text.startswith("# Eval diff: FAIL\n")
        assert "| FAIL | `rubric-judge.regressed` | max | 0 | 1 | no flips |" in text

    def test_warnings_are_shown_prominently(self) -> None:
        diff = diff_runs(run("base", BASE, target=MOCK), run("cand", BASE, target=MOCK))

        assert "> **Warning:** a target is the mock provider" in render_markdown(diff)


class TestSections:
    def test_run_identity_table(self) -> None:
        text = render_markdown(diff_runs(run("base", BASE), run("cand", BASE)))

        assert "| Run | `base` | `cand` |" in text
        assert "| Target | gemini/gemini-4-hydrogen | gemini/gemini-4-hydrogen |" in text
        assert "| Prompts | `p1` | `p1` |" in text
        assert "| Judge | gemini/gemini-4-neon (`j1`) | gemini/gemini-4-neon (`j1`) |" in text
        assert "Dataset: secondbrain, 4 cases, sha256 `aaaaaaaaaaaa`" in text

    def test_removed_judge_is_shown_as_none(self) -> None:
        diff = diff_runs(run("base", BASE), run("cand", BASE, judge=None), allow_judge_change=True)

        text = render_markdown(diff)

        assert "| Judge | gemini/gemini-4-neon (`j1`) | none |" in text
        assert "> **Warning:** judge changed" in text

    def test_metric_formatting(self) -> None:
        text = render_markdown(diff_runs(run("base", BASE), regressed_run()))

        assert "| `error_rate` | 25.0% | 50.0% | +25.0 pp (worse) |" in text
        assert "| `rubric-judge.mean` | 0.833 | 0.250 | -0.583 (worse) |" in text
        assert "| `timeout_rate` | 0.0% | 0.0% | +0.0 pp |" in text
        assert "| `latency_ms_p95` | 100.0 ms | 100.0 ms | +0.0 ms |" in text
        assert "| `rubric-judge.regressed` | - | 1 | - |" in text

    @pytest.mark.parametrize("latency", [100.04, 99.96], ids=["up", "down"])
    def test_changes_that_round_to_zero_are_not_labelled(self, latency: float) -> None:
        cand = [
            r.model_copy(update={"latency_ms": latency}) if r.status == "ok" else r for r in BASE
        ]

        text = render_markdown(diff_runs(run("base", BASE), run("cand", cand)))

        assert "| `latency_ms_p50` | 100.0 ms | 100.0 ms | +0.0 ms |" in text

    def test_cost_section_shows_target_judge_and_total(self) -> None:
        diff = diff_runs(
            priced(run("base", BASE), 0.01, 0.02), priced(run("cand", BASE), 0.012, 0.02)
        )

        text = render_markdown(diff)

        assert "| Target | $0.0100 | $0.0120 | +$0.0020 (worse) |" in text
        assert "| Judge | $0.0200 | $0.0200 | +$0.0000 |" in text
        assert "| Total | $0.0300 | $0.0320 | +$0.0020 (worse) |" in text
        assert "lower bounds" in text

    def test_unknown_costs_are_explained(self) -> None:
        text = render_markdown(diff_runs(run("base", BASE), run("cand", BASE)))

        assert "| Total | n/a | n/a | - |" in text
        assert "n/a = unpriced model or estimated tokens" in text

    def test_case_changes_are_escaped_and_capped(self) -> None:
        diff = diff_runs(run("base", BASE), regressed_run())

        text = render_markdown(diff, max_changes=1)

        assert (
            "| c1 | regressed | rubric-judge | 1.000 | 0.000 | missed \\| the PO number |" in text
        )
        assert "| c3 | new_error" not in text
        assert "…and 1 more (see the JSON report)" in text

    def test_no_case_changes(self) -> None:
        assert "No case changed." in render_markdown(
            diff_runs(run("base", BASE), run("cand", BASE))
        )

    def test_paired_tests_are_labelled_informational(self) -> None:
        text = render_markdown(diff_runs(run("base", BASE), regressed_run()))

        assert "informational, not gated" in text
        assert "| rubric-judge | 1 | 0 | 1.000 |" in text
        assert "| schema-validity | 0 | 0 | - |" in text


class TestJson:
    @pytest.mark.parametrize("with_gate", [True, False])
    def test_report_json_round_trips(self, with_gate: bool) -> None:
        diff = diff_runs(run("base", BASE), regressed_run())
        result = (
            evaluate_gate(diff, gate({"metric": "error_rate", "max": 0})) if with_gate else None
        )

        payload = json.loads(json.dumps(report_json(diff, result)))

        assert RunDiff.model_validate_json(json.dumps(payload["diff"])) == diff
        if result is None:
            assert payload["gate"] is None
        else:
            assert GateResult.model_validate_json(json.dumps(payload["gate"])) == result
