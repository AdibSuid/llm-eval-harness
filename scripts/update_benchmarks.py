"""Render the README benchmark table from a recorded live run, or as NOT YET RUN rows.

    uv run python scripts/update_benchmarks.py runs/<run_id>   # record a live run
    uv run python scripts/update_benchmarks.py                 # re-render from evidence
    uv run python scripts/update_benchmarks.py --check         # exit 1 if README is stale

The table reports one live config, Mistral by default (--config picks another).
Recording copies the run into benchmarks/<config's run name>/ so every number can be
audited; commit that directory together with README.md. Mock runs, and runs made with
other models than the config's, are refused. To go back to NOT YET RUN (for example
after the dataset changes), delete the evidence directory and re-render.
"""

import os
from pathlib import Path
from typing import Annotated

import typer

from evalharness.benchmarks import (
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
DEFAULT_CONFIG = REPO / "configs" / "secondbrain.mistral.toml"


def evidence_dir_for(config: Path) -> Path:
    return REPO / "benchmarks" / load_config(config).config.run.name


def current_dataset_sha256(config: Path) -> str:
    return load_dataset(load_config(config).dataset_path).sha256


def _display(path: Path) -> str:
    """A path as the docs show it: relative to the repo when inside it."""
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)


def expected_table(config: Path, evidence: Path, readme: Path) -> str:
    if (evidence / "summary.json").exists():
        link = Path(os.path.relpath(evidence, readme.parent)).as_posix()
        return benchmark_table(load_run(evidence), evidence_dir=link)
    loaded = load_config(config)
    dataset = load_dataset(loaded.dataset_path)
    judge = loaded.config.judge
    return placeholder_table(
        target_model=loaded.config.target.model,
        judge_model=None if judge is None else judge.model,
        dataset_name=dataset.name,
        n_cases=len(dataset),
        config_path=_display(config),
    )


def main(
    run_dir: Path | None,
    *,
    check: bool = False,
    config: Path = DEFAULT_CONFIG,
    readme: Path = README,
    evidence: Path | None = None,
) -> int:
    """Exit code: 0 done or up to date, 1 README out of date (--check), 2 refused or invalid."""
    if check and run_dir is not None:
        typer.echo("error: --check only verifies; it does not take a RUN_DIR", err=True)
        return 2
    try:
        evidence = evidence or evidence_dir_for(config)
        if run_dir is not None:
            for warning in record_evidence(
                run_dir,
                evidence,
                dataset_sha256=current_dataset_sha256(config),
                config=load_config(config).config,
            ):
                typer.echo(f"warning: {warning}", err=True)
        document = readme.read_text(encoding="utf-8")
        table = expected_table(config, evidence, readme)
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
    except (OSError, ValueError) as exc:  # BenchmarkError, ConfigError, ValidationError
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
    config: Annotated[
        Path, typer.Option("--config", exists=True, dir_okay=False, help="Live run config.")
    ] = DEFAULT_CONFIG,
) -> None:
    raise typer.Exit(main(run_dir, check=check, config=config))


if __name__ == "__main__":
    typer.run(cli)
