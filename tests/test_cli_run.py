"""`evalh run` and `evalh pairwise`, exercised offline with the shipped mock config."""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalharness import cli
from evalharness.cli import app
from evalharness.config import load_config
from evalharness.pairwise import PairwiseReport, PairwiseSummary, mock_pairwise_responder
from evalharness.providers.base import GenerationRequest, GenerationResponse
from evalharness.providers.mock import MockProvider
from evalharness.runner import load_run
from evalharness.schemas import DatasetRef, RunSummary, StatusCounts, TargetConfig, TokenUsage

REPO = Path(__file__).resolve().parents[1]
MOCK = REPO / "configs" / "secondbrain.mock.toml"
GEMINI = REPO / "configs" / "secondbrain.gemini.toml"
runner = CliRunner()


def run_dirs(out: Path) -> list[Path]:
    return sorted(p for p in out.iterdir() if p.is_dir())


@pytest.fixture
def no_env_file(tmp_path: Path) -> list[str]:
    return ["--env-file", str(tmp_path / "absent.env")]


class TestShippedConfigs:
    def test_mock_config_is_offline_and_judged(self) -> None:
        config = load_config(MOCK).config

        assert config.target.provider == "mock"
        assert config.judge is not None
        assert config.judge.provider == "mock"

    def test_gemini_config_targets_fast_tier_with_reasoning_tier_judge(self) -> None:
        config = load_config(GEMINI).config

        assert (config.target.provider, config.target.model) == ("gemini", "gemini-4-hydrogen")
        assert config.judge is not None
        assert (config.judge.provider, config.judge.model) == ("gemini", "gemini-4-neon")
        for spec in (config.target, config.judge):
            assert spec.api_key_env == "GEMINI_API_KEY"
            assert spec.params()["schema_mode"] == "json_schema"
            assert spec.temperature is None  # Gemini 4 ignores temperature


class TestRun:
    def test_mock_run_writes_artifacts_and_prints_summary(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        out = tmp_path / "runs"

        result = runner.invoke(app, ["run", "--config", str(MOCK), "--out", str(out), *no_env_file])

        assert result.exit_code == 0, result.output
        [run_dir] = run_dirs(out)
        assert {p.name for p in run_dir.iterdir()} == {
            "config.json",
            "results.jsonl",
            "summary.json",
        }
        assert f"run {run_dir.name}" in result.stdout
        assert "ok 20 · error 0 · timeout 0" in result.stdout
        assert "schema-validity" in result.stdout
        assert "cost      target n/a · judge n/a · total n/a" in result.stdout
        assert "judge " in result.stdout
        assert "pipeline self-test, not a benchmark" in result.stdout

    def test_json_output_is_the_summary(self, tmp_path: Path, no_env_file: list[str]) -> None:
        result = runner.invoke(
            app,
            ["run", "--config", str(MOCK), "--out", str(tmp_path), "--json", *no_env_file],
        )

        assert result.exit_code == 0, result.output
        summary = RunSummary.model_validate_json(result.stdout)
        assert summary.counts.ok == 20

    def test_mock_mode_override_is_recorded(self, tmp_path: Path, no_env_file: list[str]) -> None:
        result = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(MOCK),
                "--mock-mode",
                "degraded",
                "--out",
                str(tmp_path),
                *no_env_file,
            ],
        )

        assert result.exit_code == 0, result.output
        [run_dir] = run_dirs(tmp_path)
        assert load_run(run_dir).summary.target.params["mock_mode"] == "degraded"

    def test_mock_mode_on_a_live_config_is_a_usage_error(self, no_env_file: list[str]) -> None:
        result = runner.invoke(
            app, ["run", "--config", str(GEMINI), "--mock-mode", "reference", *no_env_file]
        )

        assert result.exit_code == 2
        assert "mock_mode" in result.stderr

    def test_missing_api_key_is_a_usage_error_naming_the_variable(
        self, tmp_path: Path, no_env_file: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        result = runner.invoke(
            app, ["run", "--config", str(GEMINI), "--out", str(tmp_path), *no_env_file]
        )

        assert result.exit_code == 2
        assert "GEMINI_API_KEY is not set" in result.stderr
        assert not any(tmp_path.iterdir())

    def test_key_is_read_from_the_env_file_and_real_env_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("GEMINI_API_KEY=from-file\nOTHER=1\n")
        monkeypatch.setenv("OTHER", "2")

        env = cli.environment(env_file)

        assert (env["GEMINI_API_KEY"], env["OTHER"]) == ("from-file", "2")

    def test_invalid_config_is_a_usage_error(self, tmp_path: Path, no_env_file: list[str]) -> None:
        bad = tmp_path / "bad.toml"
        bad.write_text("[run]\nname = 1\n")

        result = runner.invoke(app, ["run", "--config", str(bad), *no_env_file])

        assert result.exit_code == 2
        assert "invalid config" in result.stderr

    def test_missing_prompt_is_a_usage_error(self, tmp_path: Path, no_env_file: list[str]) -> None:
        config = tmp_path / "eval.toml"
        config.write_text(
            MOCK.read_text()
            .replace("../datasets", (REPO / "datasets").as_posix())
            .replace("../prompts/secondbrain/v1", tmp_path.as_posix())
        )

        result = runner.invoke(app, ["run", "--config", str(config), *no_env_file])

        assert result.exit_code == 2
        assert "no prompt for task" in result.stderr

    def test_invalid_dataset_exits_one(self, tmp_path: Path, no_env_file: list[str]) -> None:
        (tmp_path / "bad.jsonl").write_text("{not json\n")
        config = tmp_path / "eval.toml"
        config.write_text(
            MOCK.read_text()
            .replace("../datasets/secondbrain", (tmp_path / "bad.jsonl").as_posix())
            .replace("../prompts", (REPO / "prompts").as_posix())
        )

        result = runner.invoke(app, ["run", "--config", str(config), *no_env_file])

        assert result.exit_code == 1
        assert "invalid JSON" in result.stderr


class TestGitSha:
    def test_reads_head_when_in_a_repo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess([], 0, stdout="0123abcd" * 5 + "\n")

        monkeypatch.setattr(subprocess, "run", fake_run)

        assert cli.git_sha() == "0123abcd" * 5

    @pytest.mark.parametrize(
        "failure", [OSError("no git"), subprocess.CalledProcessError(128, "git")]
    )
    def test_none_outside_a_repo(self, monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            raise failure

        monkeypatch.setattr(subprocess, "run", fake_run)

        assert cli.git_sha() is None


class TestPairwise:
    def make_runs(self, out: Path, env: list[str]) -> tuple[Path, Path]:
        for mode in ("reference", "degraded"):
            result = runner.invoke(
                app,
                ["run", "--config", str(MOCK), "--mock-mode", mode, "--out", str(out / mode), *env],
            )
            assert result.exit_code == 0, result.output
        [ref] = run_dirs(out / "reference")
        [deg] = run_dirs(out / "degraded")
        return ref, deg

    def test_compares_two_runs_and_writes_a_report(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        ref, deg = self.make_runs(tmp_path, no_env_file)
        report_path = tmp_path / "report.json"

        result = runner.invoke(
            app,
            [
                "pairwise",
                str(ref),
                str(deg),
                "--config",
                str(MOCK),
                "--out",
                str(report_path),
                *no_env_file,
            ],
        )

        assert result.exit_code == 0, result.output
        report = json.loads(report_path.read_text())
        assert report["summary"]["wins_b"] == 0
        assert report["summary"]["n_errors"] == 0, [c["error"] for c in report["cases"]]
        assert report["summary"]["n_judged"] > 0
        assert len(report["cases"]) == 20
        assert "B win rate" in result.stdout
        assert "judge cost n/a" in result.stdout  # mock judge tokens are estimates
        assert "pipeline self-test" in result.stdout

    def test_judge_cost_uses_the_shipped_price_table(
        self, tmp_path: Path, no_env_file: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class PricedJudge(MockProvider):
            @property
            def name(self) -> str:
                return "gemini"

            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                response = await super().generate(request)
                usage = TokenUsage(input_tokens=1_000_000, output_tokens=0)
                return response.model_copy(update={"usage": usage})

        def fake_build_judge(*_args: object, **_kwargs: object) -> MockProvider:
            return PricedJudge(mock_pairwise_responder(), model="gemini-4-neon")

        ref, deg = self.make_runs(tmp_path, no_env_file)
        monkeypatch.setattr(cli, "build_judge", fake_build_judge)

        result = runner.invoke(
            app,
            [
                "pairwise",
                str(ref),
                str(deg),
                "--config",
                str(MOCK),
                "--out",
                str(tmp_path / "r.json"),
                *no_env_file,
            ],
        )

        assert result.exit_code == 0, result.output
        summary = json.loads((tmp_path / "r.json").read_text())["summary"]
        n_calls = 2 * summary["n_judged"]
        assert summary["judge_cost_usd"] == pytest.approx(n_calls * 3.00)  # neon: $3.00 / 1M input
        assert "judge cost $" in result.stdout

    def test_pairwise_sends_the_configured_judge_sampling(
        self, tmp_path: Path, no_env_file: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[tuple[float | None, int | None, int | None]] = []

        class RecordingJudge(MockProvider):
            async def generate(self, request: GenerationRequest) -> GenerationResponse:
                sent.append((request.temperature, request.max_output_tokens, request.seed))
                return await super().generate(request)

        def fake_build_judge(*_args: object, **_kwargs: object) -> MockProvider:
            return RecordingJudge(mock_pairwise_responder(), model="mock-judge")

        config = tmp_path / "judge-at-zero.toml"
        text = MOCK.read_text().replace('"../', f'"{REPO}/')
        config.write_text(
            text.replace(
                "[judge]\n", "[judge]\ntemperature = 0.0\nmax_output_tokens = 512\nseed = 7\n", 1
            )
        )
        ref, deg = self.make_runs(tmp_path, no_env_file)
        monkeypatch.setattr(cli, "build_judge", fake_build_judge)

        result = runner.invoke(
            app,
            [
                "pairwise",
                str(ref),
                str(deg),
                "--config",
                str(config),
                "--out",
                str(tmp_path / "r.json"),
                *no_env_file,
            ],
        )

        assert result.exit_code == 0, result.output
        assert sent
        assert set(sent) == {(0.0, 512, 7)}
        summary = json.loads((tmp_path / "r.json").read_text())["summary"]
        params = summary["judge"]["params"]
        assert (params["temperature"], params["max_output_tokens"], params["seed"]) == (0.0, 512, 7)

    def test_json_output_and_default_report_path(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        ref, deg = self.make_runs(tmp_path, no_env_file)
        config = tmp_path / "local.toml"
        config.write_text(
            MOCK.read_text()
            .replace('out_dir = "../runs"', f'out_dir = "{(tmp_path / "out").as_posix()}"')
            .replace("../", REPO.as_posix() + "/")
        )

        result = runner.invoke(
            app,
            ["pairwise", str(ref), str(deg), "--config", str(config), "--json", *no_env_file],
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["summary"]["n_cases"] == 20
        assert (tmp_path / "out" / f"pairwise-{ref.name}-vs-{deg.name}.json").is_file()

    def test_config_without_judge_is_a_usage_error(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        ref, deg = self.make_runs(tmp_path, no_env_file)
        config = tmp_path / "nojudge.toml"
        text = MOCK.read_text().replace("../", (REPO.as_posix() + "/"))
        config.write_text(text.split("[judge]")[0] + "[evaluators]\nrubric_judge = false\n")

        result = runner.invoke(
            app, ["pairwise", str(ref), str(deg), "--config", str(config), *no_env_file]
        )

        assert result.exit_code == 2
        assert "[judge]" in result.stderr

    def test_dataset_mismatch_is_a_usage_error(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        ref, deg = self.make_runs(tmp_path, no_env_file)
        summary_path = deg / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["dataset"]["sha256"] = "f" * 64
        summary_path.write_text(json.dumps(summary))

        result = runner.invoke(
            app, ["pairwise", str(ref), str(deg), "--config", str(MOCK), *no_env_file]
        )

        assert result.exit_code == 2
        assert "different datasets" in result.stderr

    def test_runs_from_another_dataset_version_are_refused(
        self, tmp_path: Path, no_env_file: list[str]
    ) -> None:
        ref, deg = self.make_runs(tmp_path, no_env_file)
        for run_dir in (ref, deg):
            path = run_dir / "summary.json"
            summary = json.loads(path.read_text())
            summary["dataset"]["sha256"] = "e" * 64
            path.write_text(json.dumps(summary))

        result = runner.invoke(
            app, ["pairwise", str(ref), str(deg), "--config", str(MOCK), *no_env_file]
        )

        assert result.exit_code == 2
        assert "does not match the dataset" in result.stderr

    def test_incomplete_run_is_a_usage_error(self, tmp_path: Path, no_env_file: list[str]) -> None:
        ref, _ = self.make_runs(tmp_path, no_env_file)
        empty = tmp_path / "empty-run"
        empty.mkdir()

        result = runner.invoke(
            app, ["pairwise", str(ref), str(empty), "--config", str(MOCK), *no_env_file]
        )

        assert result.exit_code == 2
        assert "summary.json" in result.stderr


def test_run_eval_script_defaults_to_the_mistral_config_and_needs_a_key(tmp_path: Path) -> None:
    env = {"PATH": "", "HOME": str(tmp_path)}

    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_eval.py"), "--env-file", str(tmp_path / "x")],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )

    assert proc.returncode == 2, proc.stderr
    assert "OPENAI_API_KEY is not set" in proc.stderr


def test_run_eval_script_runs_the_mock_config(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "run_eval.py"),
            "--config",
            str(MOCK),
            "--out",
            str(tmp_path),
            "--env-file",
            str(tmp_path / "x"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert len(run_dirs(tmp_path)) == 1


class TestRendering:
    DATASET_REF = DatasetRef(name="d", sha256="0" * 64, n_cases=1)
    LIVE = TargetConfig(
        provider="gemini", model="gemini-4-hydrogen", params={"schema_mode": "json_schema"}
    )

    def test_live_run_without_judge_or_successful_calls(self) -> None:
        summary = RunSummary(
            run_id="r",
            created_at=dt.datetime(2027, 1, 1, tzinfo=dt.UTC),
            harness_version="0.1.0",
            dataset=self.DATASET_REF,
            target=self.LIVE,
            counts=StatusCounts(error=1),
            target_cost_usd=0.0123,
            total_cost_usd=0.0123,
        )

        text = cli._render_summary(summary, Path("runs/r"))

        assert "schema_mode json_schema" in text
        assert "ok 0 · error 1 · timeout 0" in text
        assert "cost      target $0.0123 · judge none · total $0.0123" in text
        assert "lower bound" in text
        for absent in ("\njudge ", "\nlatency", "\ntokens ", "self-test"):
            assert absent not in text

    @pytest.mark.parametrize(
        ("judge", "expected"),
        [
            (None, "tokens    target 1,000 in / 200 out (provider)\n"),
            (
                TargetConfig(provider="gemini", model="gemini-4-neon"),
                "tokens    target 1,000 in / 200 out (provider) · judge n/a\n",
            ),
        ],
        ids=["no-judge", "judge-never-called"],
    )
    def test_token_line(self, judge: TargetConfig | None, expected: str) -> None:
        summary = RunSummary(
            run_id="r",
            created_at=dt.datetime(2027, 1, 1, tzinfo=dt.UTC),
            harness_version="0.1.0",
            dataset=self.DATASET_REF,
            target=self.LIVE,
            judge=judge,
            counts=StatusCounts(ok=1),
            target_usage=TokenUsage(input_tokens=1_000, output_tokens=200),
            judge_cost_usd=None if judge is None else 0.0,
        )

        assert expected in cli._render_summary(summary, Path("runs/r"))

    def test_pairwise_without_decisive_cases(self) -> None:
        summary = PairwiseSummary(
            run_a="a",
            run_b="b",
            dataset=self.DATASET_REF,
            judge=self.LIVE,
            n_cases=1,
            wins_a=0,
            wins_b=0,
            ties=1,
            n_errors=0,
            n_judged=0,
            n_consistent=0,
            consistency_rate=None,
            b_win_rate=None,
            b_win_rate_ci95=None,
        )

        text = cli._render_pairwise(PairwiseReport(summary=summary, cases=[]), Path("r.json"))

        assert "B win rate n/a (no decisive cases)" in text
        assert "judge cost n/a" in text
        assert "judged 0 · consistent across orders 0\n" in text
        assert "self-test" not in text
