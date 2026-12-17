"""Task registry: maps a task name to its input and output contracts.

The core harness is task-agnostic. A task is just a name plus two Pydantic
models. Golden cases are validated against both at load time, and model outputs
are validated against the output model at evaluation time.
"""

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue

_TASK_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")


Constraints = Callable[[BaseModel, BaseModel], list[str]]
"""(validated input, validated output) -> human-readable problems; [] means all satisfied."""


class UnknownTaskError(LookupError):
    """Raised when a case or caller references a task that is not registered."""


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    constraints: Constraints | None = None
    """Semantic checks of an output against its own input, beyond schema validity."""

    def __post_init__(self) -> None:
        if not _TASK_NAME.fullmatch(self.name):
            raise ValueError(f"invalid task name {self.name!r}: expected snake_case")

    def validate_input(self, data: Mapping[str, JsonValue]) -> BaseModel:
        return _validate_as_json(self.input_model, data)

    def validate_output(self, data: Mapping[str, JsonValue]) -> BaseModel:
        return _validate_as_json(self.output_model, data)


def _validate_as_json(model: type[BaseModel], data: Mapping[str, JsonValue]) -> BaseModel:
    # Validate in JSON mode: exactly what an LLM's raw text output would go through.
    # Strict JSON mode accepts ISO date strings but never "true" for a bool.
    return model.model_validate_json(json.dumps(data, allow_nan=False))


class TaskRegistry:
    """A name -> TaskSpec mapping. Instances are independent; there is no global state."""

    def __init__(self, specs: Iterable[TaskSpec] = ()) -> None:
        self._specs: dict[str, TaskSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: TaskSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"task {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> TaskSpec:
        try:
            return self._specs[name]
        except KeyError:
            known = ", ".join(self.names())
            raise UnknownTaskError(f"unknown task {name!r} (registered: {known})") from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)


def default_registry() -> TaskRegistry:
    """A fresh registry holding the built-in SecondBrain tasks."""
    from evalharness.tasks.secondbrain import SECONDBRAIN_TASKS

    return TaskRegistry(SECONDBRAIN_TASKS)


__all__ = ["TaskRegistry", "TaskSpec", "UnknownTaskError", "default_registry"]
