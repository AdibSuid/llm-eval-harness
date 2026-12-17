"""Docs must not drift from the repo: referenced paths exist, commands and flags are real."""

import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest
import typer.main
from typer.core import TyperCommand, TyperGroup

from evalharness.cli import app
from evalharness.diff import diff_runs, mcnemar_exact
from evalharness.pairwise import wilson_interval
from evalharness.runner import load_run

REPO = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "ARCHITECTURE.md"]
PATH_ROOTS = (
    "src/",
    "configs/",
    "scripts/",
    "datasets/",
    "baselines/",
    "prompts/",
    "tests/",
    ".github/",
)
ROOT_FILES = {
    "README.md",
    "ARCHITECTURE.md",
    "LICENSE",
    ".env.example",
    "pyproject.toml",
    "uv.lock",
    "Dockerfile",
    ".dockerignore",
}
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
CLI = typer.main.get_command(app)


def _subcommand(name: str) -> TyperCommand:
    assert isinstance(CLI, TyperGroup)
    command = CLI.commands[name]
    assert isinstance(command, TyperCommand)
    return command


RUN = _subcommand("run")


def _code(text: str) -> Iterator[str]:
    """Inline code spans, then fenced-block lines with shell continuations joined."""
    yield from re.findall(r"`([^`\n]+)`", FENCE.sub("", text))
    for block in FENCE.findall(text):
        yield from block.replace("\\\n", " ").splitlines()


def referenced_paths(text: str) -> set[str]:
    paths = set()
    for snippet in _code(text):
        for raw in snippet.split():
            token = raw.strip("\"',.;:()[]")
            if "<" in token or "*" in token or "$" in token:
                continue  # placeholders and globs
            if token.startswith(PATH_ROOTS) or token in ROOT_FILES:
                paths.add(token)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if not target.startswith(("http://", "https://", "#", "mailto:")):
            paths.add(target.split("#")[0])
    return paths


def _options(command: TyperCommand) -> set[str]:
    return {opt for p in command.params for opt in (*p.opts, *p.secondary_opts)}


def _check_command(tokens: list[str]) -> list[str]:
    """Problems with one `evalh ...` or `scripts/*.py ...` invocation."""
    flags = [t.split("=")[0] for t in tokens if t.startswith("-")]
    if tokens[0] == "evalh":
        names = [t for t in tokens[1:] if not t.startswith("-")]
        command: object = CLI
        path = ["evalh"]
        while isinstance(command, TyperGroup) and names:
            path.append(names[0])
            command = command.commands.get(names.pop(0))
        if not isinstance(command, TyperCommand):
            return [f"unknown command: {' '.join(path)}"]
        known = _options(command) | {"--help"}
        return [f"{' '.join(path)}: unknown flag {f}" for f in flags if f not in known]
    script = REPO / tokens[0]
    if not script.exists():
        return [f"missing script {tokens[0]}"]
    if tokens[0] == "scripts/run_eval.py":  # forwards its flags to `evalh run`
        known = _options(RUN)
    else:
        source = script.read_text(encoding="utf-8")
        known = {f for f in flags if f'"{f}"' in source}
    return [f"{tokens[0]}: unknown flag {f}" for f in flags if f not in known]


def command_problems(text: str) -> list[str]:
    problems = []
    for snippet in _code(text):
        line = snippet.split(" #")[0]
        try:
            words = shlex.split(line)
        except ValueError:
            continue  # prose in a code span, not a command
        if words[:1] == ["docker"]:
            # `docker run ... evalh ARGS`: the image's entrypoint is evalh, so ARGS are
            # evalh arguments. Other docker commands (build -t evalh) are not invocations.
            if words[1:2] == ["run"] and "evalh" in words:
                problems += _check_command(words[words.index("evalh") :])
            continue
        for i, word in enumerate(words):
            if word == "evalh" or (word.startswith("scripts/") and word.endswith(".py")):
                problems += _check_command(words[i:])
                break
    return problems


def doc_problems(text: str) -> list[str]:
    missing = sorted(p for p in referenced_paths(text) if not (REPO / p).exists())
    return [f"missing path {p}" for p in missing] + command_problems(text)


@pytest.mark.parametrize("doc", DOCS)
def test_doc_references_and_commands_are_real(doc: str) -> None:
    assert doc_problems((REPO / doc).read_text(encoding="utf-8")) == []


def test_readme_leads_with_problem_diagram_benchmarks_and_quickstart() -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)

    assert headings[:4] == ["The problem", "How it works", "Benchmarks", "Quickstart"]
    how_it_works = text.split("## How it works", 1)[1].split("\n## ", 1)[0]
    assert "```mermaid\nflowchart" in how_it_works
    assert "[ARCHITECTURE.md](ARCHITECTURE.md)" in text


def test_architecture_live_figures_come_from_the_committed_groq_runs() -> None:
    text = (REPO / "ARCHITECTURE.md").read_text(encoding="utf-8")
    first = load_run(REPO / "benchmarks" / "secondbrain-groq")
    second = load_run(REPO / "benchmarks" / "secondbrain-groq-aa")
    summary = first.summary
    metrics = {m.metric: m for m in diff_runs(first, second).metrics}

    def delta(metric: str) -> float:
        value = metrics[metric].delta
        assert value is not None
        return value

    def count(metric: str) -> int:
        value = metrics[metric].candidate
        assert value is not None
        return int(value)

    assert summary.target_cost_usd is not None
    assert summary.judge_cost_usd is not None
    assert summary.total_cost_usd is not None
    assert (
        f"one 20-case run cost ${summary.target_cost_usd:.4f} for the target and "
        f"${summary.judge_cost_usd:.4f} for the judge, ${summary.total_cost_usd:.4f} in total"
    ) in " ".join(text.split())
    cost = metrics["total_cost_usd"]
    assert cost.baseline
    assert cost.delta is not None
    for figure in (
        f"task-constraints pass rate {delta('task-constraints.pass_rate') * 100:+.1f} pp",
        f"judge mean score {delta('rubric-judge.mean'):+.3f}",
        (
            f"{count('rubric-judge.regressed')} judge verdicts flipped to fail and "
            f"{count('rubric-judge.improved')} to pass"
        ),
        f"total cost {cost.delta / cost.baseline * 100:+.1f}%",
    ):
        assert figure in " ".join(text.split()), figure


def test_architecture_statistics_are_computed_not_typed() -> None:
    """The worked examples in ARCHITECTURE.md must match the functions the harness uses."""
    text = (REPO / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for passes in (20, 19):
        interval = wilson_interval(passes, 20)
        assert interval is not None
        low, high = interval
        assert f"{passes} of 20 passing: {low:.1%} to {high:.1%}" in text
    for regressed, improved in ((5, 0), (4, 1)):
        p_value = mcnemar_exact(regressed, improved)
        assert p_value is not None
        improvements = "improvement" if improved == 1 else "improvements"
        assert f"{regressed} regressions and {improved} {improvements}: p = {p_value:.4f}" in text


class TestTheCheckerItself:
    """The checks above are only worth something if they can fail."""

    def test_missing_paths_and_links_are_reported(self) -> None:
        text = "See `configs/nope.toml` and [the guide](docs/missing.md).\n"

        assert doc_problems(text) == [
            "missing path configs/nope.toml",
            "missing path docs/missing.md",
        ]

    def test_unknown_commands_and_flags_are_reported(self) -> None:
        text = (
            "```bash\n"
            "uv run evalh diff a b --gate g.toml --colour\n"
            "uv run evalh report a\n"
            "uv run evalh dataset validate datasets/secondbrain --strict\n"
            "uv run python scripts/run_eval.py --config c.toml --verbose\n"
            "uv run python scripts/update_benchmarks.py --check --force\n"
            "uv run python scripts/nope.py\n"
            "```\n"
        )

        assert command_problems(text) == [
            "evalh diff: unknown flag --colour",
            "unknown command: evalh report",
            "evalh dataset validate: unknown flag --strict",
            "scripts/run_eval.py: unknown flag --verbose",
            "scripts/update_benchmarks.py: unknown flag --force",
            "missing script scripts/nope.py",
        ]

    def test_valid_commands_placeholders_and_links_pass(self) -> None:
        text = (
            "Run `evalh diff BASELINE CANDIDATE --gate FILE` on `runs/<run_id>/`.\n"
            "[License](LICENSE) · [docs](https://example.com) · [top](#top)\n"
            "```bash\n"
            "uv run evalh run --config configs/secondbrain.mock.toml \\\n"
            "  --out runs/ref   # trailing comment\n"
            "uv run evalh dataset validate datasets/secondbrain\n"
            "```\n"
        )

        assert doc_problems(text) == []

    def test_docker_run_arguments_are_checked_as_evalh_arguments(self) -> None:
        text = (
            "```bash\n"
            "docker build -t evalh .\n"
            'docker run --rm --env-file .env -v "$PWD/runs:/work/runs" evalh run --config c\n'
            "docker run --rm evalh dataset validate datasets/secondbrain --strict\n"
            "```\n"
        )

        assert command_problems(text) == ["evalh dataset validate: unknown flag --strict"]

    def test_unbalanced_quotes_in_prose_are_ignored(self) -> None:
        assert command_problems("`it's evalh diff`") == []

    def test_a_bare_group_is_not_a_command(self) -> None:
        assert command_problems("`evalh dataset`") == ["unknown command: evalh dataset"]
