"""Tests for the `evalh` command-line interface."""

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from evalharness import __version__
from evalharness.cli import app
from evalharness.dataset import load_dataset
from tests.conftest import CaseFactory, JsonlWriter

GOLDEN = Path(__file__).resolve().parents[1] / "datasets" / "secondbrain"
runner = CliRunner()


def test_version_flag_prints_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"evalh {__version__}"


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])

    assert "dataset" in result.output
    assert result.exit_code == 2


class TestValidate:
    def test_valid_dataset_exits_zero_with_summary(self) -> None:
        sha = load_dataset(GOLDEN).sha256

        result = runner.invoke(app, ["dataset", "validate", str(GOLDEN)])

        assert result.exit_code == 0, result.output
        assert result.stdout.strip() == f"OK secondbrain: 20 cases, 3 tasks, sha256={sha}"

    def test_invalid_dataset_exits_one_and_lists_every_issue_on_stderr(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("bad.jsonl", [make_case(), "{oops", make_case(id="x", task="nope")])

        result = runner.invoke(app, ["dataset", "validate", str(path)])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert f"{path}:2: invalid JSON" in result.stderr
        assert f"{path}:3 [x]: unknown task 'nope'" in result.stderr
        assert result.stderr.strip().endswith("FAIL: 2 issue(s)")

    def test_empty_directory_is_a_validation_failure(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["dataset", "validate", str(tmp_path)])

        assert result.exit_code == 1
        assert "no .jsonl files" in result.stderr

    def test_missing_path_is_a_usage_error(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["dataset", "validate", str(tmp_path / "nope.jsonl")])

        assert result.exit_code == 2
        assert "does not exist" in result.output


class TestStats:
    def test_text_output_lists_counts(self) -> None:
        result = runner.invoke(app, ["dataset", "stats", str(GOLDEN)])

        assert result.exit_code == 0, result.output
        out = result.stdout
        assert "cases: 20 (20 with reference output)" in out
        assert "  pdf_checklist_extraction: 7" in out
        assert "  synthetic: 20" in out
        assert "  edge-case: 10" in out

    def test_json_output_is_machine_readable(self) -> None:
        result = runner.invoke(app, ["dataset", "stats", str(GOLDEN), "--json"])

        assert result.exit_code == 0, result.output
        stats = json.loads(result.stdout)
        assert stats["n_cases"] == 20
        assert stats["by_task"] == {
            "daily_plan_schedule": 6,
            "email_reply_draft": 7,
            "pdf_checklist_extraction": 7,
        }
        assert stats["sha256"] == load_dataset(GOLDEN).sha256

    def test_invalid_dataset_exits_one(self, write_jsonl: JsonlWriter) -> None:
        result = runner.invoke(app, ["dataset", "stats", str(write_jsonl("bad.jsonl", ["{"]))])

        assert result.exit_code == 1
        assert "invalid JSON" in result.stderr


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "evalharness", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"evalh {__version__}"
