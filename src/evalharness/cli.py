"""`evalh` command-line interface.

Exit codes: 0 success, 1 validation failure, 2 usage error (bad flags or path).
Results go to stdout; diagnostics go to stderr, so `--json` output can be piped.
"""

from pathlib import Path
from typing import Annotated

import typer

from evalharness import __version__
from evalharness.dataset import Dataset, DatasetError, compute_stats, load_dataset

app = typer.Typer(
    name="evalh",
    help="Evaluate LLM prompt workflows against golden datasets.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
dataset_app = typer.Typer(help="Inspect and validate golden datasets.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")

DatasetPath = Annotated[
    Path,
    typer.Argument(
        exists=True, readable=True, help="A .jsonl file or a directory of .jsonl files."
    ),
]


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"evalh {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_print_version, is_eager=True, help="Show version and exit."
        ),
    ] = False,
) -> None:
    """Evaluate LLM prompt workflows against golden datasets."""


def _load_or_exit(path: Path) -> Dataset:
    try:
        return load_dataset(path)
    except DatasetError as exc:
        for issue in exc.issues:
            typer.echo(str(issue), err=True)
        typer.echo(f"FAIL: {len(exc.issues)} issue(s)", err=True)
        raise typer.Exit(code=1) from None


@dataset_app.command("validate")
def validate(path: DatasetPath) -> None:
    """Validate every case; exit 1 and list all issues if any are found."""
    ds = _load_or_exit(path)
    typer.echo(f"OK {ds.name}: {len(ds)} cases, {len(ds.tasks)} tasks, sha256={ds.sha256}")


@dataset_app.command("stats")
def stats(
    path: DatasetPath,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show case counts by task, provenance and tag."""
    report = compute_stats(_load_or_exit(path))
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return
    lines = [
        f"dataset: {report.name}",
        f"sha256: {report.sha256}",
        f"cases: {report.n_cases} ({report.n_with_reference} with reference output)",
    ]
    for title, counts in (
        ("by task", report.by_task),
        ("by provenance", report.by_provenance),
        ("by tag", report.by_tag),
    ):
        lines.append(f"{title}:")
        lines += [
            f"  {key}: {n}" for key, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
    typer.echo("\n".join(lines))
