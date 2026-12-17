"""Offline mock provider for pipeline self-tests.

Mock runs measure the *harness*, never a model: token counts are estimated
(and labelled so), there is no price, and latency is the real wall time of a
function call. Responders decide what the "model" says.
"""

import asyncio
import copy
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import JsonValue

from evalharness.providers.base import (
    GenerationRequest,
    GenerationResponse,
    PermanentProviderError,
)
from evalharness.providers.retry import Sleep
from evalharness.schemas import TokenUsage

Responder = Callable[[GenerationRequest], str]

CORRUPTIONS = ("none", "code_fence", "truncated_json", "missing_field", "dropped_item")


def estimate_tokens(text: str) -> int:
    """~4 characters per token: a rough English heuristic, used only for mock runs."""
    return math.ceil(len(text) / 4)


class MockProvider:
    def __init__(
        self,
        responder: Responder,
        *,
        model: str = "mock",
        delay_s: float = 0.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._responder = responder
        self._model = model
        self._delay_s = delay_s
        self._sleep = sleep
        self.calls: list[GenerationRequest] = []

    @property
    def name(self) -> str:
        return "mock"

    @property
    def model(self) -> str:
        return self._model

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        start = time.perf_counter()
        if self._delay_s:
            await self._sleep(self._delay_s)
        text = self._responder(request)
        usage = TokenUsage(
            input_tokens=estimate_tokens(request.system + request.user),
            output_tokens=estimate_tokens(text),
            source="estimated",
        )
        return GenerationResponse(
            text=text,
            usage=usage,
            latency_ms=(time.perf_counter() - start) * 1000,
            model=self._model,
            finish_reason="stop",
        )

    async def aclose(self) -> None:
        return None


class ScriptedResponder:
    """Replays a fixed sequence of outputs and errors (for retry/failure tests)."""

    def __init__(self, outcomes: Sequence[str | Exception]) -> None:
        self._outcomes = list(outcomes)

    def __call__(self, _request: GenerationRequest) -> str:
        if not self._outcomes:
            raise RuntimeError("mock script exhausted")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _reference_for(
    references: Mapping[str, Mapping[str, JsonValue]], request: GenerationRequest
) -> tuple[str, Mapping[str, JsonValue]]:
    case_id = request.metadata.get("case_id")
    if not isinstance(case_id, str):
        raise PermanentProviderError("mock request is missing metadata.case_id")
    if case_id not in references:
        raise PermanentProviderError(f"mock has no reference output for case '{case_id}'")
    return case_id, references[case_id]


def reference_responder(references: Mapping[str, Mapping[str, JsonValue]]) -> Responder:
    """Answers every case with its golden reference: an upper bound for the pipeline."""

    def respond(request: GenerationRequest) -> str:
        _, reference = _reference_for(references, request)
        return json.dumps(reference, ensure_ascii=False)

    return respond


class DegradedResponder:
    """Deterministically corrupts ~40% of reference outputs, seeded per (seed, case)."""

    def __init__(self, references: Mapping[str, Mapping[str, JsonValue]], *, seed: int = 0) -> None:
        self._references = references
        self._seed = seed

    def corruption_for(self, case_id: str) -> str:
        bucket = int(hashlib.sha256(f"{self._seed}:{case_id}".encode()).hexdigest(), 16) % 10
        return "none" if bucket < 6 else CORRUPTIONS[bucket - 5]

    def __call__(self, request: GenerationRequest) -> str:
        case_id, reference = _reference_for(self._references, request)
        return apply_corruption(self.corruption_for(case_id), reference)


def apply_corruption(kind: str, reference: Mapping[str, JsonValue]) -> str:
    obj: dict[str, Any] = copy.deepcopy(dict(reference))
    text = json.dumps(obj, ensure_ascii=False)
    if kind == "none":
        return text
    if kind == "code_fence":
        return f"```json\n{text}\n```"
    if kind == "truncated_json":
        return text[: len(text) // 2]
    if kind == "missing_field":
        obj.pop(next(iter(obj)), None)
        return json.dumps(obj, ensure_ascii=False)
    if kind == "dropped_item":
        if not _drop_last_list_item(obj):
            _trim_longest_string(obj)
        return json.dumps(obj, ensure_ascii=False)
    raise ValueError(f"unknown corruption {kind!r}")


def _drop_last_list_item(node: Any) -> bool:
    if isinstance(node, list) and node:
        node.pop()
        return True
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return any(_drop_last_list_item(child) for child in children)


def _trim_longest_string(obj: dict[str, Any]) -> None:
    strings = [(len(v), k) for k, v in obj.items() if isinstance(v, str)]
    if strings:
        _, key = max(strings)
        obj[key] = obj[key][: len(obj[key]) // 2].rstrip()
