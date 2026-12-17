"""Integrity checks for the shipped SecondBrain golden dataset.

Schema validity is already enforced by the loader. These tests go further and
check each reference output against its *own input*, so a wrong golden answer
(missed deadline, mis-converted time zone, phantom page number) fails CI
instead of silently becoming the bar every model is graded against.
"""

from pathlib import Path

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
    plan_problems,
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
