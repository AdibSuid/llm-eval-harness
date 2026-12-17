"""Semantic constraint checkers for SecondBrain outputs, driven by corrupted golden plans."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from evalharness.dataset import load_dataset
from evalharness.tasks import default_registry
from evalharness.tasks.secondbrain import (
    ChecklistExtraction,
    ChecklistExtractionInput,
    DailyPlan,
    DailyPlanInput,
    checklist_problems,
    plan_problems,
)

GOLDEN = load_dataset(Path(__file__).resolve().parents[1] / "datasets" / "secondbrain")
PLAN_SPEC = default_registry().get("daily_plan_schedule")
Mutation = Callable[[dict[str, Any]], object]


def problems_after(case_id: str, mutate: Mutation) -> list[str]:
    case = GOLDEN.get(case_id)
    assert case.reference_output is not None
    plan = copy.deepcopy(case.reference_output)
    mutate(plan)
    inp = PLAN_SPEC.validate_input(case.input)
    out = PLAN_SPEC.validate_output(plan)
    assert isinstance(inp, DailyPlanInput)
    assert isinstance(out, DailyPlan)
    return plan_problems(inp, out)


def set_block(index: int, **fields: str) -> Mutation:
    return lambda plan: plan["blocks"][index].update(fields)


def late_courier(plan: dict[str, Any]) -> None:
    plan["blocks"][:3] = [
        {"start": "09:00", "end": "09:30", "title": "Approve", "kind": "focus", "task_id": "t3"},
        {"start": "09:30", "end": "09:45", "title": "Book", "kind": "focus", "task_id": "t4"},
        {"start": "09:45", "end": "10:00", "title": "Approve", "kind": "focus", "task_id": "t3"},
        {"start": "10:00", "end": "10:15", "title": "Courier", "kind": "focus", "task_id": "t2"},
    ]


@pytest.mark.parametrize(
    ("case_id", "mutate", "expected"),
    [
        (
            "daily-plan-005",
            set_block(4, start="08:00", end="08:45"),
            [
                (
                    "meeting block 'Call with London supplier' 08:00-08:45 does not match any "
                    "fixed event"
                ),
                "fixed event 'Call with London supplier' is missing or at the wrong time",
            ],
        ),
        ("daily-plan-006", late_courier, ["t2: finishes 10:15 after due_by 10:00"]),
        ("daily-plan-001", set_block(1, end="10:15"), ["t1: scheduled 60 of 90 minutes"]),
        (
            "daily-plan-002",
            lambda p: p.update(unscheduled=[], notes=None),
            ["t4: scheduled 0 of 60 minutes"],
        ),
        (
            "daily-plan-002",
            lambda p: p.update(notes=None),
            ["unscheduled tasks must be explained in notes"],
        ),
        (
            "daily-plan-004",
            lambda p: p["blocks"].append(
                {"start": "15:00", "end": "16:00", "title": "x", "kind": "focus", "task_id": "t9"}
            ),
            ["block references unknown task 't9'"],
        ),
        (
            "daily-plan-001",
            lambda p: (
                p["blocks"].pop(5),
                p["blocks"].append(
                    {
                        "start": "18:00",
                        "end": "18:30",
                        "title": "Inbox",
                        "kind": "focus",
                        "task_id": "t4",
                    }
                ),
            ),
            ["focus block 18:00-18:30 is outside working hours"],
        ),
        (
            "daily-plan-004",
            lambda p: p.update(unscheduled=["t7"], notes="n"),
            ["unscheduled lists unknown tasks ['t7']"],
        ),
        (
            "daily-plan-003",
            lambda p: p.update(date="2027-01-15"),
            ["plan date 2027-01-15 != input date 2027-01-14"],
        ),
    ],
    ids=[
        "tz-not-converted",
        "deadline-missed",
        "under-scheduled",
        "silently-dropped",
        "unexplained-unscheduled",
        "unknown-task",
        "outside-hours",
        "unknown-unscheduled",
        "wrong-date",
    ],
)
def test_plan_checker_reports_each_violation(
    case_id: str, mutate: Mutation, expected: list[str]
) -> None:
    assert problems_after(case_id, mutate) == expected


def test_checklist_checker_flags_pages_beyond_the_document() -> None:
    inp = ChecklistExtractionInput(document_title="T", pages=["p1", "p2"])
    out = ChecklistExtraction.model_validate_json(
        json.dumps(
            {
                "title": "T",
                "items": [{"text": "a", "source_page": 2}, {"text": "b", "source_page": 3}],
            }
        )
    )

    assert checklist_problems(inp, out) == ["item 2 cites page 3 but the document has 2 page(s)"]


@pytest.mark.parametrize("task", ["daily_plan_schedule", "pdf_checklist_extraction"])
def test_registered_constraints_reject_mismatched_models(task: str) -> None:
    class Other(BaseModel):
        x: int = 1

    constraints = default_registry().get(task).constraints
    assert constraints is not None

    with pytest.raises(TypeError, match="constraints need"):
        constraints(Other(), Other())
