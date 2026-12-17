"""Render a run diff (and optional gate result) as Markdown or JSON.

The Markdown is written for a pull request or CI job summary: verdict and warnings
first, then what was compared, gate checks, metrics, cost, case changes and the
informational paired tests. The JSON report holds everything, uncapped.
"""

from typing import Any

from evalharness.diff import CaseChange, MetricDelta, RunDiff, RunRef
from evalharness.gate import GateResult

COST_NOTE = (
    "Costs are list-price lower bounds: failed attempts report no usage. "
    "n/a = unpriced model or estimated tokens."
)
_COSTS = (("Target", "target_cost_usd"), ("Judge", "judge_cost_usd"), ("Total", "total_cost_usd"))
_DASH = "-"


def report_json(diff: RunDiff, gate: GateResult | None = None) -> dict[str, Any]:
    return {
        "diff": diff.model_dump(mode="json"),
        "gate": None if gate is None else gate.model_dump(mode="json"),
    }


def _cell(text: str | None, limit: int = 120) -> str:
    if not text:
        return ""
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _kind(metric: str) -> str:
    if metric.endswith(("_rate", ".pass_rate")):
        return "rate"
    if metric.endswith("_usd"):
        return "usd"
    if metric.startswith("latency_ms"):
        return "ms"
    if metric.endswith(("regressed", "improved", "new_errors")):
        return "count"
    return "score"


def _value(metric: str, value: float | None) -> str:
    if value is None:
        return "n/a" if _kind(metric) != "count" else _DASH
    kind = _kind(metric)
    if kind == "rate":
        return f"{value:.1%}"
    if kind == "usd":
        return f"${value:.4f}"
    if kind == "ms":
        return f"{value:.1f} ms"
    if kind == "count":
        return f"{value:.0f}"
    return f"{value:.3f}"


def _delta(m: MetricDelta) -> str:
    """The change as displayed. better/worse is judged on the rounded value, so a change
    too small to show is neither (and never prints as -0.0)."""
    if m.delta is None:
        return _DASH
    kind = _kind(m.metric)
    if kind == "rate":
        shown, text = round(m.delta * 100, 1) + 0.0, "{:+.1f} pp"
    elif kind == "usd":
        shown, text = round(m.delta, 4) + 0.0, "{:+.4f}"
    elif kind == "ms":
        shown, text = round(m.delta, 1) + 0.0, "{:+.1f} ms"
    else:
        shown, text = round(m.delta, 3) + 0.0, "{:+.3f}"
    out = text.format(shown)
    if kind == "usd":
        out = f"{out[0]}${out[1:]}"
    if shown == 0:
        return out
    worse = shown < 0 if m.better == "higher" else shown > 0
    return f"{out} ({'worse' if worse else 'better'})"


def _target(ref: RunRef) -> str:
    return f"{ref.target.provider}/{ref.target.model}"


def _judge(ref: RunRef) -> str:
    if ref.judge is None:
        return "none"
    return f"{ref.judge.provider}/{ref.judge.model} (`{ref.judge.prompt_version}`)"


def _identity(diff: RunDiff) -> list[str]:
    a, b = diff.baseline, diff.candidate
    rows = [
        ("Run", f"`{a.run_id}`", f"`{b.run_id}`"),
        ("Target", _target(a), _target(b)),
        ("Prompts", f"`{a.target.prompt_version}`", f"`{b.target.prompt_version}`"),
        ("Judge", _judge(a), _judge(b)),
        ("Git", f"`{(a.git_sha or 'n/a')[:7]}`", f"`{(b.git_sha or 'n/a')[:7]}`"),
    ]
    ds = diff.dataset
    return [
        "| | Baseline | Candidate |",
        "| --- | --- | --- |",
        *(f"| {name} | {x} | {y} |" for name, x, y in rows),
        "",
        f"Dataset: {ds.name}, {ds.n_cases} cases, sha256 `{ds.sha256[:12]}`",
    ]


def _gate(gate: GateResult) -> list[str]:
    lines = [
        "## Gate",
        "",
        "| Status | Metric | Check | Threshold | Observed | Note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in gate.checks:
        observed = _DASH if c.observed is None else f"{c.observed:.6g}"
        lines.append(
            f"| {c.status.upper()} | `{c.metric}` | {c.check} | {c.threshold:.6g} | "
            f"{observed} | {_cell(c.note)} |"
        )
    failures = [c.message for c in gate.checks if c.status == "fail"]
    if failures:
        lines += ["", *(f"- {_cell(message, 300)}" for message in failures)]
    return lines


def _metrics(diff: RunDiff) -> list[str]:
    lines = [
        "## Metrics",
        "",
        "| Metric | Baseline | Candidate | Change |",
        "| --- | --- | --- | --- |",
    ]
    for m in diff.metrics:
        if _kind(m.metric) != "usd":
            lines.append(
                f"| `{m.metric}` | {_value(m.metric, m.baseline)} | "
                f"{_value(m.metric, m.candidate)} | {_delta(m)} |"
            )
    return lines


def _costs(diff: RunDiff) -> list[str]:
    lines = ["## Cost", "", "| | Baseline | Candidate | Change |", "| --- | --- | --- | --- |"]
    by_name = {m.metric: m for m in diff.metrics}
    for label, name in _COSTS:
        m = by_name[name]  # diff_runs always reports all three costs
        lines.append(
            f"| {label} | {_value(name, m.baseline)} | {_value(name, m.candidate)} | {_delta(m)} |"
        )
    return [*lines, "", COST_NOTE]


def _number(value: float | None) -> str:
    return _DASH if value is None else f"{value:.3f}"


def _changes(changes: list[CaseChange], limit: int) -> list[str]:
    lines = [f"## Case changes ({len(changes)})", ""]
    if not changes:
        return [*lines, "No case changed."]
    lines += [
        "| Case | Change | Evaluator | Baseline | Candidate | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in changes[:limit]:
        lines.append(
            f"| {c.case_id} | {c.kind} | {c.evaluator or _DASH} | {_number(c.baseline_value)} | "
            f"{_number(c.candidate_value)} | {_cell(c.reason)} |"
        )
    if len(changes) > limit:
        lines += ["", f"…and {len(changes) - limit} more (see the JSON report)"]
    return lines


def _paired(diff: RunDiff) -> list[str]:
    lines = [
        "## Paired tests",
        "",
        (
            "Exact McNemar test on cases whose pass/fail verdict flipped: informational, "
            "not gated. With few cases, a high p-value means the data cannot tell, "
            "not that nothing changed."
        ),
        "",
        "| Evaluator | Regressed | Improved | p-value |",
        "| --- | --- | --- | --- |",
    ]
    for t in diff.paired_tests:
        p = _DASH if t.p_value is None else f"{t.p_value:.3f}"
        lines.append(f"| {t.evaluator} | {t.regressed} | {t.improved} | {p} |")
    return lines


def render_markdown(diff: RunDiff, gate: GateResult | None = None, *, max_changes: int = 25) -> str:
    verdict = "REPORT (no gate applied)" if gate is None else ("PASS" if gate.passed else "FAIL")
    sections = [[f"# Eval diff: {verdict}"]]
    if diff.warnings:
        sections.append([f"> **Warning:** {_cell(w, 300)}" for w in diff.warnings])
    sections.append(_identity(diff))
    if gate is not None:
        sections.append(_gate(gate))
    sections += [_metrics(diff), _costs(diff), _changes(diff.changes, max_changes), _paired(diff)]
    return "\n\n".join("\n".join(section) for section in sections) + "\n"
