"""Render the README benchmark table from a recorded live run, or as NOT YET RUN rows.

    uv run python scripts/update_benchmarks.py runs/<run_id>   # record a live run
    uv run python scripts/update_benchmarks.py                 # re-render from evidence
    uv run python scripts/update_benchmarks.py --check         # exit 1 if README is stale

Recording copies the run into benchmarks/secondbrain-gemini/ so every number can be
audited; commit that directory together with README.md. Mock runs are refused. To go
back to NOT YET RUN (for example after the dataset changes), delete the evidence
directory and re-render.
"""

from pathlib import Path
from typing import Annotated

import typer

from evalharness.benchmarks import (
    EVIDENCE_DIR,
    benchmark_table,
    placeholder_table,
    read_block,
    record_evidence,
    replace_block,
)
from evalharness.config import load_config
from evalharness.dataset import load_dataset
from evalharness.runner import load_run

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
EVIDENCE = REPO / EVIDENCE_DIR
CONFIG = REPO / "configs" / "secondbrain.gemini.toml"


def current_dataset_sha256() -> str:
    return load_dataset(load_config(CONFIG).dataset_path).sha256


def expected_table(evidence: Path) -> str:
    if (evidence / "summary.json").exists():
        return benchmark_table(load_run(evidence))
    loaded = load_config(CONFIG)
    dataset = load_dataset(loaded.dataset_path)
    judge = loaded.config.judge
    return placeholder_table(
        target_model=loaded.config.target.model,
        judge_model=None if judge is None else judge.model,
        dataset_name=dataset.name,
        n_cases=len(dataset),
    )


def main(
    run_dir: Path | None,
    *,
    check: bool = False,
    readme: Path = README,
    evidence: Path = EVIDENCE,
) -> int:
    """Exit code: 0 done or up to date, 1 README out of date (--check), 2 refused or invalid."""
    if check and run_dir is not None:
        typer.echo("error: --check only verifies; it does not take a RUN_DIR", err=True)
        return 2
    try:
        if run_dir is not None:
            sha = current_dataset_sha256()
            for warning in record_evidence(run_dir, evidence, dataset_sha256=sha):
                typer.echo(f"warning: {warning}", err=True)
        document = readme.read_text(encoding="utf-8")
        table = expected_table(evidence)
        if check:
            if read_block(document) == table:
                return 0
            typer.echo(
                f"{readme}: benchmark table is out of date; "
                "run `uv run python scripts/update_benchmarks.py`",
                err=True,
            )
            return 1
        readme.write_text(replace_block(document, table), encoding="utf-8")
    except (OSError, ValueError) as exc:  # BenchmarkError and ValidationError are ValueErrors
        typer.echo(f"error: {exc}", err=True)
        return 2
    source = evidence if (evidence / "summary.json").exists() else "NOT YET RUN placeholder"
    typer.echo(f"{readme}: benchmark table rendered from {source}")
    return 0


def cli(
    run_dir: Annotated[
        Path | None, typer.Argument(file_okay=False, help="Live run directory to record.")
    ] = None,
    check: Annotated[
        bool, typer.Option("--check", help="Exit 1 if the README table is out of date.")
    ] = False,
) -> None:
    raise typer.Exit(main(run_dir, check=check))


if __name__ == "__main__":
    typer.run(cli)
