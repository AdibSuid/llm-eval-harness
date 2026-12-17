"""Input/output contracts for the three SecondBrain AI workflows.

These models check *structure and internal consistency* only (for example,
blocks in a plan must not overlap). Whether an output is consistent with its
input (all tasks scheduled, deadlines met) is a semantic check for evaluators.
"""

import datetime as dt
import itertools
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    AwareDatetime,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

from evalharness.schemas import NonBlankStr, Slug, StrictModel
from evalharness.tasks import TaskSpec


def _naive_time(value: dt.time) -> dt.time:
    # Mixing offset-aware and naive times makes comparisons raise TypeError, so a
    # plan's clock times are always local to the plan's IANA time zone.
    if value.tzinfo is not None:
        raise ValueError("clock time must not include a UTC offset; set the time zone instead")
    return value


def _iana_timezone(value: str) -> str:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown IANA time zone {value!r}") from None
    return value


ClockTime = Annotated[dt.time, AfterValidator(_naive_time)]
IanaTimezone = Annotated[str, AfterValidator(_iana_timezone)]


def _require_end_after_start(start: dt.time, end: dt.time) -> None:
    if end <= start:
        raise ValueError(f"end must be after start (got {start:%H:%M}-{end:%H:%M})")


# --- pdf_checklist_extraction -------------------------------------------------


class ChecklistExtractionInput(StrictModel):
    """Text already extracted from a PDF, one string per page (page 1 first)."""

    document_title: NonBlankStr
    pages: list[str] = Field(min_length=1)


class ChecklistItem(StrictModel):
    text: NonBlankStr
    section: NonBlankStr | None = None
    due_date: dt.date | None = None
    source_page: PositiveInt | None = None


class ChecklistExtraction(StrictModel):
    title: NonBlankStr
    items: list[ChecklistItem]


# --- email_reply_draft --------------------------------------------------------


class EmailMessage(StrictModel):
    sender: NonBlankStr
    sent_at: AwareDatetime
    subject: str
    body: NonBlankStr


class EmailReplyInput(StrictModel):
    """A thread (oldest first) to reply to, on behalf of ``user_name``."""

    user_name: NonBlankStr
    thread: list[EmailMessage] = Field(min_length=1)
    instructions: NonBlankStr | None = None

    @field_validator("thread")
    @classmethod
    def _chronological(cls, thread: list[EmailMessage]) -> list[EmailMessage]:
        if any(b.sent_at < a.sent_at for a, b in itertools.pairwise(thread)):
            raise ValueError("thread must be in chronological order (oldest first)")
        return thread


class EmailReplyDraft(StrictModel):
    subject: NonBlankStr
    body: NonBlankStr
    tone: Literal["formal", "neutral", "casual"]
    needs_human_review: bool
    review_reason: NonBlankStr | None = None

    @model_validator(mode="after")
    def _review_reason_matches_flag(self) -> Self:
        if self.needs_human_review and self.review_reason is None:
            raise ValueError("review_reason is required when needs_human_review is true")
        if not self.needs_human_review and self.review_reason is not None:
            raise ValueError("review_reason must be null when needs_human_review is false")
        return self


# --- daily_plan_schedule ------------------------------------------------------


class PlanTask(StrictModel):
    id: Slug
    title: NonBlankStr
    estimate_minutes: int = Field(gt=0, le=24 * 60)
    priority: Literal["high", "medium", "low"]
    due_by: ClockTime | None = None


class FixedEvent(StrictModel):
    """A calendar commitment. ``timezone`` defaults to the plan's time zone."""

    title: NonBlankStr
    start: ClockTime
    end: ClockTime
    kind: Literal["meeting", "break"] = "meeting"
    timezone: IanaTimezone | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        _require_end_after_start(self.start, self.end)
        return self


class DailyPlanInput(StrictModel):
    date: dt.date
    timezone: IanaTimezone
    work_start: ClockTime
    work_end: ClockTime
    tasks: list[PlanTask]
    fixed_events: list[FixedEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.work_end <= self.work_start:
            raise ValueError("work_end must be after work_start")
        ids = [t.id for t in self.tasks]
        if dupes := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"duplicate task id(s): {dupes}")
        return self


class PlanBlock(StrictModel):
    start: ClockTime
    end: ClockTime
    title: NonBlankStr
    kind: Literal["focus", "meeting", "break"]
    task_id: Slug | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _require_end_after_start(self.start, self.end)
        if self.kind == "focus" and self.task_id is None:
            raise ValueError("focus blocks require a task_id")
        if self.kind != "focus" and self.task_id is not None:
            raise ValueError("only focus blocks may reference a task_id")
        return self


class DailyPlan(StrictModel):
    date: dt.date
    blocks: list[PlanBlock]
    unscheduled: list[Slug] = Field(default_factory=list)
    notes: NonBlankStr | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ordered = sorted(self.blocks, key=lambda b: b.start)
        for prev, nxt in itertools.pairwise(ordered):
            if nxt.start < prev.end:
                raise ValueError(
                    f"blocks overlap: {prev.start:%H:%M}-{prev.end:%H:%M} and "
                    f"{nxt.start:%H:%M}-{nxt.end:%H:%M}"
                )
        if dupes := sorted({i for i in self.unscheduled if self.unscheduled.count(i) > 1}):
            raise ValueError(f"duplicate unscheduled task id(s): {dupes}")
        scheduled = {b.task_id for b in self.blocks if b.task_id is not None}
        if both := sorted(scheduled.intersection(self.unscheduled)):
            raise ValueError(f"task id(s) are both scheduled and unscheduled: {both}")
        return self


SECONDBRAIN_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        name="pdf_checklist_extraction",
        description="Extract actionable checklist items from text extracted from a PDF.",
        input_model=ChecklistExtractionInput,
        output_model=ChecklistExtraction,
    ),
    TaskSpec(
        name="email_reply_draft",
        description="Draft a reply to an email thread, flagging risky threads for human review.",
        input_model=EmailReplyInput,
        output_model=EmailReplyDraft,
    ),
    TaskSpec(
        name="daily_plan_schedule",
        description="Schedule a day's tasks around fixed calendar events and working hours.",
        input_model=DailyPlanInput,
        output_model=DailyPlan,
    ),
)
