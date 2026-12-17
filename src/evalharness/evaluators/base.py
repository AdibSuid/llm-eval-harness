"""Evaluator contract.

An evaluator scores one result for one case. Returning ``None`` means "not
applicable" (e.g. latency of a call that failed); raising :class:`EvaluatorError`
means "could not score" (e.g. the judge is down). The runner records the latter in
``EvalResult.evaluator_errors`` so an evaluator outage never looks like a model failure.
"""

from typing import Protocol

from evalharness.schemas import EvalCase, EvalResult, Score


class EvaluatorError(Exception):
    """The evaluator could not produce a score for this result."""


class Evaluator(Protocol):
    @property
    def name(self) -> str: ...

    async def evaluate(self, case: EvalCase, result: EvalResult, /) -> Score | None: ...
