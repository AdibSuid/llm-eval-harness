"""Integrity checks for the shipped SecondBrain golden dataset.

Schema validity is already enforced by the loader. These tests go further and
check each reference output against its *own input*, so a wrong golden answer
(missed deadline, mis-converted time zone, phantom page number) fails CI
instead of silently becoming the bar every model is graded against.
"""

import datetime as dt
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from evalharness.dataset import Dataset, load_dataset
from evalharness.schemas import EvalCase
from evalharness.tasks import default_registry
from evalharness.tasks.secondbrain import (
    ChecklistExtraction,
    ChecklistExtractionInput,
    DailyPlan,
    DailyPlanInput,
    EmailReplyDraft,
    FixedEvent,
)

GOLDEN = Path(__file__).resolve().parents[1] / "datasets" / "secondbrain"
PLAN, EMAIL, CHECKLIST = "daily_plan_schedule", "email_reply_draft", "pdf_checklist_extraction"
REGISTRY = default_registry()


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return load_dataset(GOLDEN)


def cases_for(task: str) -> list[EvalCase]:
    return list(load_dataset(GOLDEN).by_task(task))


def parsed(case: EvalCase) -> tuple[object, object]:
    spec = REGISTRY.get(case.task)
    assert case.reference_output is not None
    return spec.validate_input(case.input), spec.validate_output(case.reference_output)


class TestComposition:
    def test_has_twenty_cases_across_the_three_tasks(self, dataset: Dataset) -> None:
        counts = {task: len(dataset.by_task(task)) for task in dataset.tasks}

        assert counts == {PLAN: 6, EMAIL: 7, CHECKLIST: 7}

    def test_every_case_is_labelled_synthetic(self, dataset: Dataset) -> None:
        assert {c.provenance for c in dataset} == {"synthetic"}

    def test_every_case_is_fully_specified(self, dataset: Dataset) -> None:
        for case in dataset:
            assert case.description, case.id
            assert case.reference_output is not None, case.id
            assert len(case.criteria) >= 2, case.id

    @pytest.mark.parametrize("task", [PLAN, EMAIL, CHECKLIST])
    def test_every_task_includes_edge_cases(self, dataset: Dataset, task: str) -> None:
        assert any("edge-case" in c.tags for c in dataset.by_task(task))

    def test_case_ids_are_prefixed_by_task(self, dataset: Dataset) -> None:
        prefixes = {PLAN: "daily-plan-", EMAIL: "email-reply-", CHECKLIST: "pdf-checklist-"}

        for case in dataset:
            assert case.id.startswith(prefixes[case.task]), case.id


@pytest.mark.parametrize("case", cases_for(CHECKLIST), ids=lambda c: c.id)
def test_checklist_source_pages_exist(case: EvalCase) -> None:
    inp, out = parsed(case)
    assert isinstance(inp, ChecklistExtractionInput)
    assert isinstance(out, ChecklistExtraction)

    for item in out.items:
        assert item.source_page is None or item.source_page <= len(inp.pages), item.text


@pytest.mark.parametrize("case", cases_for(EMAIL), ids=lambda c: c.id)
def test_email_review_flag_matches_human_review_tag(case: EvalCase) -> None:
    _, out = parsed(case)
    assert isinstance(out, EmailReplyDraft)

    assert out.needs_human_review == ("human-review" in case.tags)


@pytest.mark.parametrize("case", cases_for(PLAN), ids=lambda c: c.id)
def test_daily_plan_reference_is_consistent_with_its_input(case: EvalCase) -> None:
    inp, out = parsed(case)
    assert isinstance(inp, DailyPlanInput)
    assert isinstance(out, DailyPlan)

    assert plan_problems(inp, out) == []


# --- helpers -------------------------------------------------------------------

Window = tuple[str, str, dt.time, dt.time]  # title, kind, start, end (plan-local)


def _minutes(t: dt.time) -> int:
    return t.hour * 60 + t.minute


def _local_window(inp: DailyPlanInput, ev: FixedEvent) -> Window:
    if ev.timezone is None:
        return ev.title, ev.kind, ev.start, ev.end
    src, dst = ZoneInfo(ev.timezone), ZoneInfo(inp.timezone)

    def convert(t: dt.time) -> dt.time:
        return dt.datetime.combine(inp.date, t, tzinfo=src).astimezone(dst).time()

    return ev.title, ev.kind, convert(ev.start), convert(ev.end)


def _overlap(a: Window, b: Window) -> bool:
    return a[2] < b[3] and b[2] < a[3]


def plan_problems(inp: DailyPlanInput, out: DailyPlan) -> list[str]:
    problems: list[str] = []
    if out.date != inp.date:
        problems.append(f"plan date {out.date} != input date {inp.date}")

    tasks = {t.id: t for t in inp.tasks}
    events = [_local_window(inp, ev) for ev in inp.fixed_events]
    placed = {(b.title, b.kind, b.start, b.end) for b in out.blocks if b.kind != "focus"}

    for window in placed:
        if window not in events:
            problems.append(f"block {window} does not match any fixed event")
    for ev in events:
        clashes = any(_overlap(ev, other) for other in events if other is not ev)
        if not clashes and ev not in placed:
            problems.append(f"fixed event {ev[0]!r} is missing or at the wrong time")

    minutes: dict[str, int] = defaultdict(int)
    last_end: dict[str, dt.time] = {}
    for b in out.blocks:
        if b.kind != "focus" or b.task_id is None:
            continue
        if b.task_id not in tasks:
            problems.append(f"block references unknown task {b.task_id!r}")
            continue
        if b.start < inp.work_start or b.end > inp.work_end:
            problems.append(f"focus block {b.start}-{b.end} is outside working hours")
        minutes[b.task_id] += _minutes(b.end) - _minutes(b.start)
        last_end[b.task_id] = max(b.end, last_end.get(b.task_id, b.end))

    for task_id, task in tasks.items():
        if task_id in out.unscheduled:
            continue
        if minutes[task_id] != task.estimate_minutes:
            problems.append(
                f"{task_id}: scheduled {minutes[task_id]} of {task.estimate_minutes} minutes"
            )
        if task.due_by is not None and task_id in last_end and last_end[task_id] > task.due_by:
            problems.append(f"{task_id}: finishes {last_end[task_id]} after due_by {task.due_by}")

    if unknown := sorted(set(out.unscheduled) - tasks.keys()):
        problems.append(f"unscheduled lists unknown tasks {unknown}")
    if out.unscheduled and out.notes is None:
        problems.append("unscheduled tasks must be explained in notes")
    return problems
