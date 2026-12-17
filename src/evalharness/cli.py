"""`evalh` command-line interface.

Exit codes: 0 success, 1 validation or regression-gate failure, 2 usage error (bad
flags, path, config, missing API key, runs that cannot be compared). Results go to
stdout; diagnostics go to stderr, so `--json` output can be piped. API keys come from
the environment or a local .env file; real environment variables win over the file.
"""

import asyncio
import json
import os
import re
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from dotenv import dotenv_values

from evalharness import __version__
from evalharness.config import ConfigError, LoadedConfig, build_judge, load_config
from evalharness.dataset import Dataset, DatasetError, compute_stats, load_dataset
from evalharness.diff import DiffError, diff_runs
from evalharness.gate import GateError, GateResult, evaluate_gate, load_gate
from evalharness.pairwise import (
    PairwiseError,
    PairwiseReport,
    compare_runs,
    mock_pairwise_responder,
)
from evalharness.pricing import PriceTable
from evalharness.prompts import PromptError
from evalharness.report import render_markdown, report_json
from evalharness.runner import LoadedRun, SamplingParams, load_run, run_from_config
from evalharness.schemas import RunSummary, TokenUsage
from evalharness.tasks import default_registry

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


# --- run and pairwise ----------------------------------------------------------------

SELF_TEST_NOTE = (
    "NOTE: mock provider -- this is a pipeline self-test, not a benchmark. "
    "Do not report these numbers as model results."
)


class MockMode(StrEnum):
    reference = "reference"
    degraded = "degraded"


ConfigPath = Annotated[
    Path,
    typer.Option("--config", "-c", exists=True, dir_okay=False, help="Run config (TOML)."),
]
EnvFile = Annotated[
    Path,
    typer.Option("--env-file", help="Optional .env file with API keys; real env vars win."),
]
JsonFlag = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]


def _usage_error(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=2)


def environment(env_file: Path) -> dict[str, str]:
    env = {}
    if env_file.is_file():
        env = {k: v for k, v in dotenv_values(env_file).items() if v is not None}
    env.update(os.environ)
    return env


def git_sha() -> str | None:
    """HEAD of the current git checkout, if there is one: recorded for reproducibility."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if re.fullmatch(r"[0-9a-f]{7,40}", sha) else None


def _config_or_exit(path: Path) -> LoadedConfig:
    try:
        return load_config(path)
    except ConfigError as exc:
        _usage_error(str(exc))


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _usage_text(usage: TokenUsage | None) -> str:
    if usage is None:
        return "n/a"
    return f"{usage.input_tokens:,} in / {usage.output_tokens:,} out ({usage.source})"


def _render_summary(summary: RunSummary, run_dir: Path) -> str:
    target, ds, counts = summary.target, summary.dataset, summary.counts
    lines = [
        f"run {summary.run_id} -> {run_dir}",
        f"dataset   {ds.name} ({ds.n_cases} cases, sha256 {ds.sha256[:12]})",
        (
            f"target    {target.provider}/{target.model}  prompts {target.prompt_version}  "
            f"schema_mode {target.params.get('schema_mode', 'n/a')}"
        ),
    ]
    if summary.judge is not None:
        lines.append(
            f"judge     {summary.judge.provider}/{summary.judge.model}  "
            f"prompt {summary.judge.prompt_version}"
        )
    lines.append(f"status    ok {counts.ok} · error {counts.error} · timeout {counts.timeout}")
    if summary.latency_ms_p50 is not None and summary.latency_ms_p95 is not None:
        lines.append(
            f"latency   p50 {summary.latency_ms_p50:.1f} ms · p95 {summary.latency_ms_p95:.1f} ms"
        )
    if summary.target_usage is not None or summary.judge_usage is not None:
        tokens = f"tokens    target {_usage_text(summary.target_usage)}"
        if summary.judge is not None:
            tokens += f" · judge {_usage_text(summary.judge_usage)}"
        lines.append(tokens)
    judge_cost = "none" if summary.judge is None else _money(summary.judge_cost_usd)
    lines.append(
        f"cost      target {_money(summary.target_cost_usd)} · judge {judge_cost} "
        f"· total {_money(summary.total_cost_usd)}"
    )
    lines.append(
        "          list prices; a lower bound (failed attempts report no usage); "
        "n/a = unpriced model or estimated tokens"
    )
    lines.append(f"{'evaluator':<18}{'scored':>7}{'errors':>8}{'mean':>8}{'pass':>9}")
    for agg in summary.aggregates:
        mean = "-" if agg.mean is None else f"{agg.mean:.3f}"
        rate = "-" if agg.pass_rate is None else f"{agg.pass_rate:.1%}"
        lines.append(f"{agg.evaluator:<18}{agg.n_scored:>7}{agg.n_errors:>8}{mean:>8}{rate:>9}")
    if target.provider == "mock":
        lines.append(SELF_TEST_NOTE)
    return "\n".join(lines)


@app.command("run")
def run(
    config: ConfigPath,
    mock_mode: Annotated[
        MockMode | None,
        typer.Option("--mock-mode", help="Override the mock target's mode (mock configs only)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", file_okay=False, help="Directory for run artifacts."),
    ] = None,
    env_file: EnvFile = Path(".env"),
    as_json: JsonFlag = False,
) -> None:
    """Run a dataset against the configured target, score it and save the run."""
    loaded = _config_or_exit(config)
    if mock_mode is not None:
        try:
            loaded = loaded.with_target_overrides(mock_mode=mock_mode.value)
        except ConfigError as exc:
            _usage_error(str(exc))
    try:
        artifacts = asyncio.run(
            run_from_config(loaded, env=environment(env_file), git_sha=git_sha(), out_dir=out)
        )
    except DatasetError as exc:
        for issue in exc.issues:
            typer.echo(str(issue), err=True)
        typer.echo(f"FAIL: {len(exc.issues)} dataset issue(s)", err=True)
        raise typer.Exit(code=1) from None
    except (ConfigError, PromptError) as exc:
        _usage_error(str(exc))
    if as_json:
        typer.echo(artifacts.summary.model_dump_json(indent=2))
    else:
        typer.echo(_render_summary(artifacts.summary, artifacts.run_dir))


def _run_or_exit(run_dir: Path) -> LoadedRun:
    try:
        return load_run(run_dir)
    except (OSError, ValueError) as exc:  # ValidationError is a ValueError
        _usage_error(f"cannot read run {run_dir}: {exc}")


def _render_pairwise(report: PairwiseReport, path: Path) -> str:
    s = report.summary
    judged = f"judged {s.n_judged} · consistent across orders {s.n_consistent}" + (
        "" if s.consistency_rate is None else f" ({s.consistency_rate:.1%})"
    )
    if s.b_win_rate is None or s.b_win_rate_ci95 is None:
        rate = "B win rate n/a (no decisive cases)"
    else:
        low, high = s.b_win_rate_ci95
        rate = (
            f"B win rate {s.b_win_rate:.1%} (95% CI {low:.1%}-{high:.1%}) "
            f"over {s.wins_a + s.wins_b} decisive cases"
        )
    lines = [
        (
            f"pairwise A={s.run_a} vs B={s.run_b} ({s.n_cases} cases, "
            f"judge {s.judge.provider}/{s.judge.model})"
        ),
        f"A wins {s.wins_a} · B wins {s.wins_b} · ties {s.ties} · errors {s.n_errors}",
        judged,
        rate,
        (
            f"judge cost {_money(s.judge_cost_usd)} · tokens {_usage_text(s.judge_usage)} "
            "(list prices; lower bound)"
        ),
        f"report: {path}",
    ]
    if s.judge.provider == "mock":
        lines.append(SELF_TEST_NOTE)
    return "\n".join(lines)


@app.command("pairwise")
def pairwise(
    run_a: Annotated[Path, typer.Argument(file_okay=False, help="Run directory A (baseline).")],
    run_b: Annotated[Path, typer.Argument(file_okay=False, help="Run directory B (candidate).")],
    config: ConfigPath,
    out: Annotated[
        Path | None, typer.Option("--out", dir_okay=False, help="Where to write the report.")
    ] = None,
    env_file: EnvFile = Path(".env"),
    as_json: JsonFlag = False,
) -> None:
    """Compare two runs case by case with the config's judge, in both orders."""
    loaded = _config_or_exit(config)
    judge_spec = loaded.config.judge
    if judge_spec is None:
        _usage_error(f"{config}: pairwise needs a [judge] section")
    a, b = _run_or_exit(run_a), _run_or_exit(run_b)
    dataset = _load_or_exit(loaded.dataset_path)
    if a.summary.dataset.sha256 == b.summary.dataset.sha256 != dataset.sha256:
        _usage_error(
            f"the runs were evaluated on dataset {a.summary.dataset.sha256[:12]}, which does not "
            f"match the dataset at {loaded.dataset_path} ({dataset.sha256[:12]})"
        )

    async def compare() -> PairwiseReport:
        judge = build_judge(
            judge_spec, env=environment(env_file), mock_responder=mock_pairwise_responder()
        )
        try:
            return await compare_runs(
                a,
                b,
                cases=dataset.cases,
                registry=default_registry(),
                judge=judge,
                retry=judge_spec.retry.policy(),
                concurrency=loaded.config.run.concurrency,
                judge_params=judge_spec.params(),
                judge_sampling=SamplingParams(
                    temperature=judge_spec.temperature,
                    max_output_tokens=judge_spec.max_output_tokens,
                    seed=judge_spec.seed,
                ),
                prices=PriceTable.default(),
            )
        finally:
            await judge.aclose()

    try:
        report = asyncio.run(compare())
    except (ConfigError, PairwiseError) as exc:
        _usage_error(str(exc))
    path = out or loaded.out_dir / f"pairwise-{a.summary.run_id}-vs-{b.summary.run_id}.json"
    payload = {
        "summary": report.summary.model_dump(mode="json"),
        "cases": [c.model_dump(mode="json") for c in report.cases],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    typer.echo(json.dumps(payload, indent=2) if as_json else _render_pairwise(report, path))


class ReportFormat(StrEnum):
    md = "md"
    json = "json"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _gate_line(result: GateResult) -> str:
    failed = sum(c.status == "fail" for c in result.checks)
    skipped = sum(c.status == "skipped" for c in result.checks)
    if result.passed:
        extra = f", {skipped} skipped" if skipped else ""
        return f"gate: PASS ({len(result.checks)} checks{extra})"
    return f"gate: FAIL: {failed} of {len(result.checks)} check(s) failed"


@app.command("diff")
def diff(
    baseline: Annotated[Path, typer.Argument(file_okay=False, help="Baseline run directory.")],
    candidate: Annotated[Path, typer.Argument(file_okay=False, help="Candidate run directory.")],
    gate: Annotated[
        Path | None,
        typer.Option(
            "--gate", exists=True, dir_okay=False, help="Gate rules (TOML); exit 1 if any fail."
        ),
    ] = None,
    fmt: Annotated[
        ReportFormat, typer.Option("--format", help="What to print on stdout.")
    ] = ReportFormat.md,
    md_out: Annotated[
        Path | None, typer.Option("--md-out", dir_okay=False, help="Also write the Markdown here.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", dir_okay=False, help="Also write the JSON here.")
    ] = None,
    max_changes: Annotated[
        int, typer.Option("--max-changes", min=0, help="Case changes listed in the Markdown.")
    ] = 25,
    allow_judge_change: Annotated[
        bool,
        typer.Option(
            "--allow-judge-change", help="Compare even if the judge model or prompt changed."
        ),
    ] = False,
) -> None:
    """Diff two runs and optionally apply a regression gate (exit 1 on failure)."""
    gate_config = None
    if gate is not None:
        try:
            gate_config = load_gate(gate)
        except GateError as exc:
            _usage_error(str(exc))
    base, cand = _run_or_exit(baseline), _run_or_exit(candidate)
    try:
        result = diff_runs(base, cand, allow_judge_change=allow_judge_change)
    except DiffError as exc:
        _usage_error(str(exc))
    gate_result = None if gate_config is None else evaluate_gate(result, gate_config)
    markdown = render_markdown(result, gate_result, max_changes=max_changes)
    as_json = json.dumps(report_json(result, gate_result), indent=2, ensure_ascii=False) + "\n"
    if md_out is not None:
        _write_atomic(md_out, markdown)
    if json_out is not None:
        _write_atomic(json_out, as_json)
    typer.echo(markdown if fmt is ReportFormat.md else as_json, nl=False)
    if gate_result is not None:
        typer.echo(_gate_line(gate_result), err=True)
        if not gate_result.passed:
            raise typer.Exit(code=1)
