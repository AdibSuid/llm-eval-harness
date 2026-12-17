"""Tests for the task registry and the SecondBrain task input/output contracts."""

import datetime as dt
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from evalharness.tasks import TaskRegistry, TaskSpec, UnknownTaskError, default_registry
from evalharness.tasks.secondbrain import (
    ChecklistExtraction,
    ChecklistExtractionInput,
    DailyPlan,
    EmailReplyDraft,
)

CHECKLIST = "pdf_checklist_extraction"
EMAIL = "email_reply_draft"
PLAN = "daily_plan_schedule"


class _Dummy(BaseModel):
    x: int


def dummy_spec(name: str = "dummy_task") -> TaskSpec:
    return TaskSpec(name=name, description="d", input_model=_Dummy, output_model=_Dummy)


def validate_output(task: str, data: dict[str, Any]) -> BaseModel:
    return default_registry().get(task).validate_output(data)


def validate_input(task: str, data: dict[str, Any]) -> BaseModel:
    return default_registry().get(task).validate_input(data)


class TestTaskRegistry:
    def test_default_registry_contains_the_three_secondbrain_tasks(self) -> None:
        assert default_registry().names() == (PLAN, EMAIL, CHECKLIST)

    def test_default_registry_returns_independent_instances(self) -> None:
        first, second = default_registry(), default_registry()

        first.register(dummy_spec())

        assert "dummy_task" in first
        assert "dummy_task" not in second

    def test_register_rejects_duplicate_names(self) -> None:
        registry = TaskRegistry([dummy_spec()])

        with pytest.raises(ValueError, match="already registered"):
            registry.register(dummy_spec())

    def test_get_unknown_task_lists_known_tasks(self) -> None:
        registry = TaskRegistry([dummy_spec("alpha"), dummy_spec("beta")])

        with pytest.raises(
            UnknownTaskError, match=r"unknown task 'gamma' \(registered: alpha, beta\)"
        ):
            registry.get("gamma")

    def test_len_and_contains(self) -> None:
        registry = TaskRegistry([dummy_spec("alpha")])

        assert len(registry) == 1
        assert "alpha" in registry
        assert 42 not in registry

    @pytest.mark.parametrize("bad_name", ["", "Has Space", "kebab-case", "9lives"])
    def test_spec_rejects_malformed_names(self, bad_name: str) -> None:
        with pytest.raises(ValueError, match="invalid task name"):
            dummy_spec(bad_name)


class TestJsonModeValidation:
    def test_validate_output_parses_iso_dates_from_json_strings(self) -> None:
        out = validate_output(
            CHECKLIST, {"title": "T", "items": [{"text": "a", "due_date": "2027-01-08"}]}
        )

        assert isinstance(out, ChecklistExtraction)
        assert out.items[0].due_date == dt.date(2027, 1, 8)

    def test_validate_input_returns_the_task_input_model(self) -> None:
        out = validate_input(CHECKLIST, {"document_title": "T", "pages": ["text"]})

        assert isinstance(out, ChecklistExtractionInput)


class TestChecklistContracts:
    def test_accepts_empty_items(self) -> None:
        out = validate_output(CHECKLIST, {"title": "Bulletin", "items": []})

        assert isinstance(out, ChecklistExtraction)
        assert out.items == []

    @pytest.mark.parametrize(
        ("item", "field"),
        [
            ({"text": "a", "due_date": "08/01/2027"}, "due_date"),
            ({"text": "a", "source_page": 0}, "source_page"),
            ({"text": "   "}, "text"),
            ({"text": "a", "priority": "high"}, "priority"),
        ],
    )
    def test_rejects_invalid_items(self, item: dict[str, Any], field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            validate_output(CHECKLIST, {"title": "T", "items": [item]})

    def test_input_requires_at_least_one_page(self) -> None:
        with pytest.raises(ValidationError, match="pages"):
            validate_input(CHECKLIST, {"document_title": "T", "pages": []})


def draft(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "subject": "Re: Hello",
        "body": "Hi Dan, Thursday works.",
        "tone": "neutral",
        "needs_human_review": False,
        "review_reason": None,
    }
    payload.update(overrides)
    return payload


def email_input(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "user_name": "Aisyah Karim",
        "thread": [
            {
                "sender": "Daniel Tan <daniel@example.com>",
                "sent_at": "2027-01-11T09:00:00+08:00",
                "subject": "Hello",
                "body": "Can we meet?",
            }
        ],
        "instructions": None,
    }
    payload.update(overrides)
    return payload


class TestEmailContracts:
    def test_accepts_valid_draft(self) -> None:
        assert isinstance(validate_output(EMAIL, draft()), EmailReplyDraft)

    def test_review_flag_requires_reason(self) -> None:
        with pytest.raises(ValidationError, match="review_reason is required"):
            validate_output(EMAIL, draft(needs_human_review=True))

    def test_reason_without_review_flag_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="review_reason must be null"):
            validate_output(EMAIL, draft(review_reason="looks risky"))

    def test_review_flag_must_be_a_json_boolean(self) -> None:
        with pytest.raises(ValidationError, match="needs_human_review"):
            validate_output(EMAIL, draft(needs_human_review="false"))

    def test_rejects_unknown_tone(self) -> None:
        with pytest.raises(ValidationError, match="tone"):
            validate_output(EMAIL, draft(tone="aggressive"))

    def test_input_thread_must_not_be_empty(self) -> None:
        with pytest.raises(ValidationError, match="thread"):
            validate_input(EMAIL, email_input(thread=[]))

    def test_input_requires_timezone_aware_timestamps(self) -> None:
        thread = email_input()["thread"]
        thread[0]["sent_at"] = "2027-01-11T09:00:00"

        with pytest.raises(ValidationError, match="sent_at"):
            validate_input(EMAIL, email_input(thread=thread))

    def test_input_thread_must_be_chronological(self) -> None:
        first = email_input()["thread"][0]
        earlier = {**first, "sent_at": "2027-01-10T09:00:00+08:00"}

        with pytest.raises(ValidationError, match="chronological"):
            validate_input(EMAIL, email_input(thread=[first, earlier]))


def plan_input(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "date": "2027-01-12",
        "timezone": "Asia/Kuala_Lumpur",
        "work_start": "09:00",
        "work_end": "18:00",
        "tasks": [
            {"id": "t1", "title": "Review schedule", "estimate_minutes": 60, "priority": "high"}
        ],
        "fixed_events": [
            {"title": "Lunch", "start": "12:30", "end": "13:30", "kind": "break"},
        ],
    }
    payload.update(overrides)
    return payload


def block(start: str, end: str, kind: str = "focus", task_id: str | None = "t1") -> dict[str, Any]:
    return {"start": start, "end": end, "title": "x", "kind": kind, "task_id": task_id}


def plan(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "date": "2027-01-12",
        "blocks": [block("09:00", "10:00"), block("12:30", "13:30", "break", None)],
        "unscheduled": [],
        "notes": None,
    }
    payload.update(overrides)
    return payload


class TestDailyPlanInputContracts:
    def test_accepts_valid_input(self) -> None:
        validate_input(PLAN, plan_input())

    def test_rejects_unknown_timezone(self) -> None:
        with pytest.raises(ValidationError, match="unknown IANA time zone"):
            validate_input(PLAN, plan_input(timezone="Mars/Olympus_Mons"))

    def test_rejects_path_like_timezone(self) -> None:
        with pytest.raises(ValidationError, match="unknown IANA time zone"):
            validate_input(PLAN, plan_input(timezone="../../etc/passwd"))

    def test_work_end_must_follow_work_start(self) -> None:
        with pytest.raises(ValidationError, match="work_end must be after work_start"):
            validate_input(PLAN, plan_input(work_start="18:00", work_end="09:00"))

    def test_rejects_duplicate_task_ids(self) -> None:
        task = plan_input()["tasks"][0]

        with pytest.raises(ValidationError, match="duplicate task id"):
            validate_input(PLAN, plan_input(tasks=[task, task]))

    def test_fixed_event_end_must_follow_start(self) -> None:
        event = {"title": "Call", "start": "15:00", "end": "15:00"}

        with pytest.raises(ValidationError, match="end must be after start"):
            validate_input(PLAN, plan_input(fixed_events=[event]))

    def test_rejects_timezone_aware_clock_times(self) -> None:
        # Mixed aware/naive times would make comparisons raise TypeError downstream.
        with pytest.raises(ValidationError, match="must not include a UTC offset"):
            validate_input(PLAN, plan_input(work_start="09:00+08:00"))


class TestDailyPlanOutputContracts:
    def test_accepts_valid_plan(self) -> None:
        out = validate_output(PLAN, plan())

        assert isinstance(out, DailyPlan)
        assert out.blocks[0].start == dt.time(9, 0)

    def test_accepts_unsorted_but_non_overlapping_blocks(self) -> None:
        validate_output(
            PLAN, plan(blocks=[block("12:30", "13:30", "break", None), block("09:00", "10:00")])
        )

    def test_accepts_back_to_back_blocks(self) -> None:
        validate_output(PLAN, plan(blocks=[block("09:00", "10:00"), block("10:00", "11:00")]))

    def test_rejects_overlapping_blocks_regardless_of_order(self) -> None:
        with pytest.raises(ValidationError, match="overlap"):
            validate_output(PLAN, plan(blocks=[block("10:00", "11:00"), block("09:00", "10:30")]))

    def test_rejects_block_ending_before_it_starts(self) -> None:
        with pytest.raises(ValidationError, match="end must be after start"):
            validate_output(PLAN, plan(blocks=[block("10:00", "09:00")]))

    def test_focus_block_requires_task_id(self) -> None:
        with pytest.raises(ValidationError, match="focus blocks require a task_id"):
            validate_output(PLAN, plan(blocks=[block("09:00", "10:00", "focus", None)]))

    def test_non_focus_block_must_not_reference_a_task(self) -> None:
        with pytest.raises(ValidationError, match="only focus blocks"):
            validate_output(PLAN, plan(blocks=[block("09:00", "10:00", "meeting", "t1")]))

    def test_rejects_duplicate_unscheduled_ids(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            validate_output(PLAN, plan(blocks=[], unscheduled=["t2", "t2"]))

    def test_unscheduled_task_cannot_also_be_scheduled(self) -> None:
        with pytest.raises(ValidationError, match="both scheduled and unscheduled"):
            validate_output(PLAN, plan(unscheduled=["t1"]))
