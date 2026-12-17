"""The committed mock baseline that CI gates against, and the script that regenerates it."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from evalharness.config import load_config
from evalharness.diff import DiffError, diff_runs
from evalharness.gate import evaluate_gate, load_gate
from evalharness.runner import load_run, run_from_config

pytestmark = pytest.mark.anyio

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "baselines" / "secondbrain-mock"
REGENERATE = "run `uv run python scripts/update_baseline.py` and commit the result"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "update_baseline", REPO / "scripts" / "update_baseline.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_baseline_is_a_reference_mock_run() -> None:
    baseline = load_run(BASELINE)

    assert sorted(p.name for p in BASELINE.iterdir()) == [
        "config.json",
        "results.jsonl",
        "summary.json",
    ]
    assert baseline.summary.target.provider == "mock"
    assert baseline.summary.target.params["mock_mode"] == "reference"
    assert baseline.summary.counts.ok == baseline.summary.dataset.n_cases


async def test_current_pipeline_passes_the_gate_against_the_committed_baseline(
    tmp_path: Path,
) -> None:
    """Mirrors the CI gate step, so drift shows up locally before a push."""
    fresh = await run_from_config(
        load_config(REPO / "configs" / "secondbrain.mock.toml"), env={}, out_dir=tmp_path
    )
    try:
        diff = diff_runs(load_run(BASELINE), load_run(fresh.run_dir))
    except DiffError as exc:
        pytest.fail(f"baseline is stale ({exc}); {REGENERATE}")

    result = evaluate_gate(diff, load_gate(REPO / "configs" / "gate.mock.toml"))

    failures = [c.message for c in result.checks if c.status == "fail"]
    assert result.passed, f"{failures}; if the change is intended, {REGENERATE}"


def test_update_baseline_writes_a_comparable_baseline(tmp_path: Path) -> None:
    target = tmp_path / "baseline"
    (target / "stale-extra-file.json").parent.mkdir()
    (target / "stale-extra-file.json").write_text("{}")

    run_id = load_script().main(target)

    regenerated = load_run(target)
    assert regenerated.summary.run_id == run_id
    assert sorted(p.name for p in target.iterdir()) == [
        "config.json",
        "results.jsonl",
        "summary.json",
    ]
    assert diff_runs(load_run(BASELINE), regenerated).changes == []
