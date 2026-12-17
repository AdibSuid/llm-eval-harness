"""`evalh diff`: report and regression gate over two run directories, offline."""

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalharness.cli import app
from evalharness.diff import RunDiff

REPO = Path(__file__).resolve().parents[1]
MOCK = REPO / "configs" / "secondbrain.mock.toml"
MOCK_GATE = REPO / "configs" / "gate.mock.toml"
runner = CliRunner()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("runs")
    made = {}
    for name, mode in (("base", "reference"), ("same", "reference"), ("degraded", "degraded")):
        out = root / name
        result = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(MOCK),
                "--mock-mode",
                mode,
                "--out",
                str(out),
                "--env-file",
                str(root / "absent.env"),
            ],
        )
        assert result.exit_code == 0, result.output
        [made[name]] = list(out.iterdir())
    return made


def copy_run(src: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(src, tmp_path / src.name))


def edit_summary(run_dir: Path, **changes: object) -> None:
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text())
    for dotted, value in changes.items():
        node = summary
        *parents, leaf = dotted.split("__")
        for key in parents:
            node = node[key]
        node[leaf] = value
    path.write_text(json.dumps(summary))


class TestGate:
    def test_unchanged_pipeline_passes(self, runs: dict[str, Path]) -> None:
        result = runner.invoke(
            app, ["diff", str(runs["base"]), str(runs["same"]), "--gate", str(MOCK_GATE)]
        )

        assert result.exit_code == 0, result.output
        assert result.stdout.startswith("# Eval diff: PASS\n")
        assert "gate: PASS" in result.stderr

    def test_degraded_pipeline_fails_with_exit_one(self, runs: dict[str, Path]) -> None:
        result = runner.invoke(
            app, ["diff", str(runs["base"]), str(runs["degraded"]), "--gate", str(MOCK_GATE)]
        )

        assert result.exit_code == 1, result.output
        assert result.stdout.startswith("# Eval diff: FAIL\n")
        assert "gate: FAIL" in result.stderr
        assert "check(s) failed" in result.stderr

    def test_without_a_gate_it_only_reports(self, runs: dict[str, Path]) -> None:
        result = runner.invoke(app, ["diff", str(runs["base"]), str(runs["degraded"])])

        assert result.exit_code == 0, result.output
        assert result.stdout.startswith("# Eval diff: REPORT (no gate applied)\n")


class TestOutputs:
    def test_json_format(self, runs: dict[str, Path]) -> None:
        result = runner.invoke(
            app,
            [
                "diff",
                str(runs["base"]),
                str(runs["degraded"]),
                "--gate",
                str(MOCK_GATE),
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert payload["gate"]["passed"] is False
        assert RunDiff.model_validate_json(json.dumps(payload["diff"])).changes

    def test_writes_markdown_and_json_files(self, runs: dict[str, Path], tmp_path: Path) -> None:
        md, js = tmp_path / "out" / "report.md", tmp_path / "out" / "report.json"

        result = runner.invoke(
            app,
            [
                "diff",
                str(runs["base"]),
                str(runs["same"]),
                "--gate",
                str(MOCK_GATE),
                "--md-out",
                str(md),
                "--json-out",
                str(js),
            ],
        )

        assert result.exit_code == 0, result.output
        assert md.read_text() == result.stdout
        assert json.loads(js.read_text())["gate"]["passed"] is True

    def test_max_changes_caps_the_markdown_table(self, runs: dict[str, Path]) -> None:
        result = runner.invoke(
            app, ["diff", str(runs["base"]), str(runs["degraded"]), "--max-changes", "1"]
        )

        assert "more (see the JSON report)" in result.stdout


class TestUsageErrors:
    def test_different_dataset_versions(self, runs: dict[str, Path], tmp_path: Path) -> None:
        cand = copy_run(runs["same"], tmp_path)
        edit_summary(cand, dataset__sha256="f" * 64)

        result = runner.invoke(app, ["diff", str(runs["base"]), str(cand)])

        assert result.exit_code == 2
        assert "different dataset versions" in result.stderr

    def test_judge_change_needs_explicit_permission(
        self, runs: dict[str, Path], tmp_path: Path
    ) -> None:
        cand = copy_run(runs["same"], tmp_path)
        edit_summary(cand, judge__model="other-judge")

        refused = runner.invoke(app, ["diff", str(runs["base"]), str(cand)])
        allowed = runner.invoke(app, ["diff", str(runs["base"]), str(cand), "--allow-judge-change"])

        assert refused.exit_code == 2
        assert "--allow-judge-change" in refused.stderr
        assert allowed.exit_code == 0, allowed.output
        assert "judge changed" in allowed.stdout

    def test_schema_v1_run_is_rejected(self, runs: dict[str, Path], tmp_path: Path) -> None:
        old = copy_run(runs["same"], tmp_path)
        edit_summary(old, schema_version=1)

        result = runner.invoke(app, ["diff", str(runs["base"]), str(old)])

        assert result.exit_code == 2
        assert "cannot read run" in result.stderr
        assert "schema_version" in result.stderr

    def test_invalid_gate_file(self, runs: dict[str, Path], tmp_path: Path) -> None:
        bad = tmp_path / "gate.toml"
        bad.write_text('[[rule]]\nmetric = "error_rate"\n')

        result = runner.invoke(
            app, ["diff", str(runs["base"]), str(runs["same"]), "--gate", str(bad)]
        )

        assert result.exit_code == 2
        assert "at least one of" in result.stderr

    def test_missing_run_directory(self, runs: dict[str, Path], tmp_path: Path) -> None:
        result = runner.invoke(app, ["diff", str(runs["base"]), str(tmp_path / "nope")])

        assert result.exit_code == 2
        assert "summary.json" in result.stderr
