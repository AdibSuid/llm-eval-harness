"""The README benchmark table: rendered only from a recorded live run, never typed by hand."""

import datetime as dt
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from evalharness.benchmarks import (
    END,
    NOT_RUN,
    START,
    BenchmarkError,
    benchmark_table,
    check_recordable,
    placeholder_table,
    read_block,
    record_evidence,
    replace_block,
)
from evalharness.config import load_config
from evalharness.runner import LoadedRun, load_run, summarize, write_run
from evalharness.schemas import DatasetRef, EvalResult, Score, TargetConfig, TokenUsage

REPO = Path(__file__).resolve().parents[1]
GEMINI_PATH = REPO / "configs" / "secondbrain.gemini.toml"
MISTRAL_PATH = REPO / "configs" / "secondbrain.mistral.toml"
GROQ_PATH = REPO / "configs" / "secondbrain.groq.toml"
GEMINI = load_config(GEMINI_PATH).config
LINK = "benchmarks/secondbrain-gemini"
SHA = "c" * 64
NOW = dt.datetime(2027, 1, 12, 9, 30, tzinfo=dt.UTC)
RUN_ID = "20270112T093000Z-live01"
TARGET = TargetConfig(
    provider="gemini",
    model="gemini-4-hydrogen",
    prompt_version="f2faf126ee86",
    params={"schema_mode": "json_schema"},
)
JUDGE = TargetConfig(provider="gemini", model="gemini-4-neon", prompt_version="be19e9a4e5c5")
EVALUATORS = ("schema-validity", "task-constraints", "rubric-judge")
USAGE = TokenUsage(input_tokens=100, output_tokens=50)


def judge_score(value: float, passed: bool, cost: float | None = 0.002) -> Score:
    return Score(
        evaluator="rubric-judge",
        value=value,
        passed=passed,
        usage=USAGE,
        cost_usd=cost,
    )


def check(evaluator: str, passed: bool) -> Score:
    return Score(evaluator=evaluator, value=float(passed), passed=passed)


def ok(
    case_id: str, latency: float, *scores: Score, cost: float | None = 0.001, **extra: object
) -> EvalResult:
    return EvalResult.model_validate(
        {
            "run_id": "live",
            "case_id": case_id,
            "status": "ok",
            "raw_output": "{}",
            "latency_ms": latency,
            "usage": USAGE,
            "cost_usd": cost,
            "scores": list(scores),
            **extra,
        }
    )


LIVE_RESULTS = [
    ok(
        "c1",
        1000,
        check("schema-validity", True),
        check("task-constraints", True),
        judge_score(1.0, True),
    ),
    ok(
        "c2",
        3000,
        check("schema-validity", True),
        check("task-constraints", False),
        judge_score(0.5, False),
    ),
    ok(
        "c3",
        2000,
        check("schema-validity", False),
        evaluator_errors={"rubric-judge": "verdict was not valid JSON"},
    ),
    EvalResult(run_id="live", case_id="c4", status="error", error="HTTP 500"),
]


def live_run(
    results: Sequence[EvalResult] = LIVE_RESULTS,
    *,
    target: TargetConfig = TARGET,
    judge: TargetConfig | None = JUDGE,
    evaluators: Sequence[str] = EVALUATORS,
    sha: str = SHA,
    git_sha: str | None = "abc1234def5678abc1234def5678abc1234def56",
) -> LoadedRun:
    results = [r.model_copy(update={"run_id": RUN_ID}) for r in results]
    summary = summarize(
        results,
        run_id=RUN_ID,
        created_at=NOW,
        dataset=DatasetRef(name="secondbrain", sha256=sha, n_cases=len(results)),
        target=target,
        judge=judge,
        evaluator_names=evaluators,
        git_sha=git_sha,
    )
    return LoadedRun(summary=summary, results=results)


def render(run: LoadedRun) -> str:
    return benchmark_table(run, evidence_dir=LINK)


def rows(table: str) -> dict[str, str]:
    lines = [line for line in table.splitlines() if line.startswith("| ")]
    cells = [line.strip("|").split(" | ") for line in lines[1:] if not line.startswith("| ---")]
    return {label.strip(): value.strip() for label, value in cells}


class TestLiveTable:
    def test_header_names_the_models_and_dataset(self) -> None:
        table = render(live_run())

        assert table.splitlines()[0] == (
            "| Metric (dataset `secondbrain`, 4 cases) "
            "| `gemini-4-hydrogen` target, `gemini-4-neon` judge |"
        )

    def test_pass_rates_show_counts_and_a_wilson_interval(self) -> None:
        values = rows(render(live_run()))

        assert values["Schema validity, pass rate"] == "66.7% (2/3, 95% CI 20.8% to 93.9%)"
        assert values["Task constraints, pass rate"] == "50.0% (1/2, 95% CI 9.5% to 90.5%)"

    def test_judge_row_reports_scored_cases_and_judge_errors(self) -> None:
        values = rows(render(live_run()))

        assert values["Rubric judge, mean score (0 to 1)"] == (
            "0.750 over 2 scored cases, pass rate 50.0%, 1 judge error"
        )

    def test_failures_latency_and_costs(self) -> None:
        values = rows(render(live_run()))

        assert values["Failed target calls"] == "1 error, 0 timeouts (of 4 cases)"
        assert values["Latency p50 / p95"] == "2,000 ms / 3,000 ms"
        assert values["Target cost per run (list price, lower bound)"] == "$0.0030"
        assert values["Judge cost per run (list price, lower bound)"] == "$0.0040"
        assert values["Total cost per run (list price, lower bound)"] == "$0.0070"

    def test_unknown_costs_and_missing_evaluators_are_explained(self) -> None:
        results = [
            r.model_copy(
                update={
                    "cost_usd": None,
                    "scores": [s for s in r.scores if s.evaluator == "schema-validity"],
                    "evaluator_errors": {},
                }
            )
            for r in LIVE_RESULTS
        ]

        values = rows(render(live_run(results, judge=None, evaluators=["schema-validity"])))

        assert values["Target cost per run (list price, lower bound)"] == (
            "n/a (unpriced model or estimated tokens)"
        )
        assert values["Judge cost per run (list price, lower bound)"] == "n/a (no judge)"
        assert values["Task constraints, pass rate"] == "not run"
        assert values["Rubric judge, mean score (0 to 1)"] == "not run"

    def test_singular_and_plural_judge_errors(self) -> None:
        two = [
            *LIVE_RESULTS[:2],
            LIVE_RESULTS[2],
            LIVE_RESULTS[2].model_copy(update={"case_id": "c5"}),
        ]

        judge_row = rows(render(live_run(two)))["Rubric judge, mean score (0 to 1)"]

        assert judge_row.endswith("2 judge errors")

    def test_scores_without_a_verdict_are_left_out_of_pass_rates(self) -> None:
        mixed = [
            ok("c1", 1000, check("schema-validity", True)),
            ok("c2", 1000, Score(evaluator="schema-validity", value=0.5)),
            ok("c3", 1000, check("schema-validity", False)),
        ]

        values = rows(render(live_run(mixed, evaluators=["schema-validity"])))

        assert values["Schema validity, pass rate"].startswith("50.0% (1/2, ")

    def test_nothing_scored(self) -> None:
        unscored = [
            ok(
                f"c{i}",
                1000,
                check("schema-validity", False),
                evaluator_errors={"rubric-judge": "timed out"},
            )
            for i in range(3)
        ]

        values = rows(render(live_run(unscored)))

        assert values["Task constraints, pass rate"] == "n/a (no case scored)"
        assert values["Rubric judge, mean score (0 to 1)"] == "no case scored, 3 judge errors"

    def test_judge_without_verdicts_or_errors(self) -> None:
        unjudged = [
            ok("c1", 1000, Score(evaluator="rubric-judge", value=1.0, usage=USAGE, cost_usd=0.002)),
            ok("c2", 1000, Score(evaluator="rubric-judge", value=0.5, usage=USAGE, cost_usd=0.002)),
        ]

        values = rows(render(live_run(unjudged, evaluators=["rubric-judge"])))

        assert values["Rubric judge, mean score (0 to 1)"] == "0.750 over 2 scored cases"

    def test_every_call_failed(self) -> None:
        values = rows(render(live_run(LIVE_RESULTS[3:])))

        assert values["Latency p50 / p95"] == "n/a (no successful case)"
        assert values["Failed target calls"] == "1 error, 0 timeouts (of 1 case)"

    def test_provenance_line(self) -> None:
        table = render(live_run())

        assert "run `20270112T093000Z-live01` (2027-01-12 09:30 UTC, git `abc1234`)" in table
        assert "dataset sha256 `cccccccccccc`" in table
        assert "target prompts `f2faf126ee86`, schema mode `json_schema`" in table
        assert "judge prompt `be19e9a4e5c5`" in table
        assert "One run" in table
        assert "[`benchmarks/secondbrain-gemini/`](benchmarks/secondbrain-gemini/)" in table

    def test_unknown_git_commit_and_schema_mode(self) -> None:
        plain = TARGET.model_copy(update={"params": {}})

        table = render(live_run(target=plain, judge=None, git_sha=None))

        assert "git `unknown`" in table
        assert "schema mode `none`" in table
        assert "judge prompt" not in table


class TestPlaceholder:
    def test_every_metric_is_marked_not_yet_run(self) -> None:
        table = placeholder_table(
            target_model="gemini-4-hydrogen",
            judge_model="gemini-4-neon",
            dataset_name="secondbrain",
            n_cases=20,
            config_path="configs/x.toml",
        )

        values = rows(table)
        assert table.splitlines()[0] == (
            "| Metric (dataset `secondbrain`, 20 cases) "
            "| `gemini-4-hydrogen` target, `gemini-4-neon` judge |"
        )
        assert set(values.values()) == {NOT_RUN}
        assert list(values) == list(rows(render(live_run())))
        assert "`uv run python scripts/run_eval.py --config configs/x.toml`" in table
        assert (
            "`uv run python scripts/update_benchmarks.py --config configs/x.toml runs/<run_id>`"
        ) in table

    def test_without_a_judge(self) -> None:
        table = placeholder_table(
            target_model="m", judge_model=None, dataset_name="d", n_cases=1, config_path="c"
        )

        assert "| `m` target, no judge |" in table
        assert "1 case)" in table


class TestBlock:
    DOC = f"# Title\n\nintro\n\n{START}\nold table\n{END}\n\nafter\n"

    def test_replace_and_read(self) -> None:
        updated = replace_block(self.DOC, "new table")

        assert updated == f"# Title\n\nintro\n\n{START}\nnew table\n{END}\n\nafter\n"
        assert read_block(updated) == "new table"
        assert replace_block(updated, "new table") == updated

    @pytest.mark.parametrize(
        ("doc", "message"),
        [
            ("no markers here", "exactly one"),
            (f"{START}\n{END}\n{START}\n{END}\n", "exactly one"),
            (f"{END}\n{START}\n", "before"),
        ],
    )
    def test_bad_markers(self, doc: str, message: str) -> None:
        with pytest.raises(BenchmarkError, match=message):
            read_block(doc)
        with pytest.raises(BenchmarkError, match=message):
            replace_block(doc, "x")


class TestRecordable:
    def test_a_clean_live_run_is_recordable(self) -> None:
        assert check_recordable(live_run(LIVE_RESULTS[:3]), dataset_sha256=SHA, config=GEMINI) == []

    def test_failed_calls_are_recorded_with_a_warning(self) -> None:
        assert check_recordable(live_run(), dataset_sha256=SHA, config=GEMINI) == [
            "1 of 4 cases failed (error or timeout); the table reports them as failures"
        ]

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"target": TargetConfig(provider="mock", model="mock-target")}, "mock provider"),
            ({"judge": TargetConfig(provider="mock", model="mock-judge")}, "mock provider"),
            ({"results": LIVE_RESULTS[3:]}, "no case succeeded"),
            ({"sha": "d" * 64}, "different dataset version"),
            ({"target": TARGET.model_copy(update={"model": "other"})}, "made with"),
            ({"judge": None}, "made with"),
        ],
    )
    def test_unrecordable_runs(self, kwargs: dict[str, object], message: str) -> None:
        with pytest.raises(BenchmarkError, match=message):
            check_recordable(live_run(**kwargs), dataset_sha256=SHA, config=GEMINI)  # type: ignore[arg-type]


class TestRecordEvidence:
    def write(self, tmp_path: Path, run: LoadedRun) -> Path:
        return write_run(tmp_path / "runs", run.results, run.summary, {"target": {"model": "m"}})

    def test_copies_the_run_and_replaces_older_evidence(self, tmp_path: Path) -> None:
        evidence = tmp_path / "benchmarks" / "secondbrain-gemini"
        evidence.mkdir(parents=True)
        (evidence / "old.json").write_text("{}")
        run_dir = self.write(tmp_path, live_run())

        warnings = record_evidence(run_dir, evidence, dataset_sha256=SHA, config=GEMINI)

        assert len(warnings) == 1
        assert sorted(p.name for p in evidence.iterdir()) == [
            "config.json",
            "results.jsonl",
            "summary.json",
        ]
        assert load_run(evidence) == load_run(run_dir)

    def test_refuses_before_touching_existing_evidence(self, tmp_path: Path) -> None:
        evidence = tmp_path / "evidence"
        evidence.mkdir()
        (evidence / "summary.json").write_text("previous")
        run_dir = self.write(tmp_path, live_run(sha="d" * 64))

        with pytest.raises(BenchmarkError):
            record_evidence(run_dir, evidence, dataset_sha256=SHA, config=GEMINI)
        assert (evidence / "summary.json").read_text() == "previous"

    def test_refuses_an_evidence_directory_with_subdirectories(self, tmp_path: Path) -> None:
        evidence = tmp_path / "evidence"
        (evidence / "nested").mkdir(parents=True)

        with pytest.raises(BenchmarkError, match="subdirector"):
            record_evidence(
                self.write(tmp_path, live_run()), evidence, dataset_sha256=SHA, config=GEMINI
            )


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "update_benchmarks", REPO / "scripts" / "update_benchmarks.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestScript:
    def test_repo_readme_table_matches_the_recorded_evidence(self) -> None:
        """No benchmark number reaches the README unless the script rendered it."""
        assert load_script().main(None, check=True) == 0

    def test_repo_readme_reports_the_groq_config_by_default(self) -> None:
        block = read_block((REPO / "README.md").read_text())

        assert load_script().DEFAULT_CONFIG == GROQ_PATH
        assert "`openai/gpt-oss-20b` target, `openai/gpt-oss-120b` judge" in block

    def test_evidence_directory_is_named_after_the_config(self) -> None:
        script = load_script()

        assert script.evidence_dir_for(GROQ_PATH) == REPO / "benchmarks" / "secondbrain-groq"
        assert script.evidence_dir_for(MISTRAL_PATH) == REPO / "benchmarks" / "secondbrain-mistral"
        assert script.evidence_dir_for(GEMINI_PATH) == REPO / "benchmarks" / "secondbrain-gemini"

    def test_check_render_and_record(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        script = load_script()
        readme = tmp_path / "README.md"
        readme.write_text(f"intro\n{START}\nhand-typed 99%\n{END}\n")
        evidence = tmp_path / "evidence"
        paths = {"readme": readme, "evidence": evidence, "config": GEMINI_PATH}

        assert script.main(None, check=True, **paths) == 1
        assert "out of date" in capsys.readouterr().err

        assert script.main(None, **paths) == 0
        assert NOT_RUN in read_block(readme.read_text())
        assert "--config configs/secondbrain.gemini.toml" in read_block(readme.read_text())
        assert script.main(None, check=True, **paths) == 0

        live = live_run(LIVE_RESULTS, sha=script.current_dataset_sha256(GEMINI_PATH))
        run_dir = write_run(tmp_path / "runs", live.results, live.summary, {})
        assert script.main(run_dir, **paths) == 0
        assert read_block(readme.read_text()) == benchmark_table(
            load_run(evidence), evidence_dir="evidence"
        )
        assert "warning: 1 of 4 cases failed" in capsys.readouterr().err
        assert script.main(None, check=True, **paths) == 0

    def test_refusal_is_a_usage_error_and_changes_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        script = load_script()
        readme = tmp_path / "README.md"
        readme.write_text(f"{START}\nx\n{END}\n")
        mock = live_run(target=TargetConfig(provider="mock", model="mock-target"))
        run_dir = write_run(tmp_path / "runs", mock.results, mock.summary, {})

        assert script.main(run_dir, readme=readme, evidence=tmp_path / "evidence") == 2
        assert "mock provider" in capsys.readouterr().err
        assert readme.read_text() == f"{START}\nx\n{END}\n"
        assert not (tmp_path / "evidence").exists()

    def test_a_run_made_for_another_config_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        script = load_script()
        readme = tmp_path / "README.md"
        readme.write_text(f"{START}\nx\n{END}\n")
        gemini = live_run(sha=script.current_dataset_sha256(MISTRAL_PATH))
        run_dir = write_run(tmp_path / "runs", gemini.results, gemini.summary, {})

        code = script.main(run_dir, config=MISTRAL_PATH, readme=readme, evidence=tmp_path / "ev")

        assert code == 2
        assert "made with gemini/gemini-4-hydrogen" in capsys.readouterr().err
        assert not (tmp_path / "ev").exists()

    def test_check_does_not_take_a_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert load_script().main(tmp_path, check=True) == 2
        assert "--check only verifies" in capsys.readouterr().err
