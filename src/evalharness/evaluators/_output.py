"""Helpers shared by evaluators that need the candidate output as validated data."""

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from evalharness.jsonutil import parse_output
from evalharness.schemas import EvalCase
from evalharness.tasks import TaskRegistry

_MAX_REASONS = 3


@dataclass(frozen=True, slots=True)
class ValidOutput:
    value: dict[str, Any]
    """The output as the model wrote it (after stripping a code fence)."""
    model: BaseModel
    """The same output validated against the task's output model."""


def validated_output(registry: TaskRegistry, case: EvalCase, raw: str | None) -> ValidOutput | None:
    parsed = parse_output(raw)
    if parsed.value is None:
        return None
    try:
        return ValidOutput(parsed.value, registry.get(case.task).validate_output(parsed.value))
    except ValidationError:
        return None


def validation_messages(exc: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
        for err in exc.errors(include_url=False)
    ]


def summarise(messages: list[str]) -> str:
    shown = "; ".join(messages[:_MAX_REASONS])
    hidden = len(messages) - _MAX_REASONS
    return f"{shown} (+{hidden} more)" if hidden > 0 else shown
