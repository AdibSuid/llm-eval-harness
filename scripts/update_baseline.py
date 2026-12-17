"""Regenerate the committed mock baseline that the CI regression gate compares against.

    uv run python scripts/update_baseline.py

Regenerate it after an intended change to the dataset, the judge prompt or the mock
pipeline. Until then `evalh diff` refuses the comparison (dataset or judge changed) or
the gate fails. Review `git diff baselines/` before committing the result.
"""

import asyncio
import shutil
import tempfile
from pathlib import Path

import typer

from evalharness.cli import git_sha
from evalharness.config import load_config
from evalharness.runner import run_from_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "secondbrain.mock.toml"
BASELINE = REPO / "baselines" / "secondbrain-mock"
FILES = ("config.json", "results.jsonl", "summary.json")


def main(baseline_dir: Path = BASELINE) -> str:
    """Run the mock config offline and replace the files in ``baseline_dir``."""
    if baseline_dir.exists() and any(p.is_dir() for p in baseline_dir.iterdir()):
        raise SystemExit(f"{baseline_dir} holds subdirectories; refusing to overwrite it")
    with tempfile.TemporaryDirectory() as tmp:
        run = asyncio.run(
            run_from_config(load_config(CONFIG), env={}, git_sha=git_sha(), out_dir=Path(tmp))
        )
        baseline_dir.mkdir(parents=True, exist_ok=True)
        for stale in baseline_dir.iterdir():
            stale.unlink()
        for name in FILES:
            shutil.copyfile(run.run_dir / name, baseline_dir / name)
    typer.echo(f"baseline {run.summary.run_id} -> {baseline_dir}")
    return run.summary.run_id


if __name__ == "__main__":
    main()
