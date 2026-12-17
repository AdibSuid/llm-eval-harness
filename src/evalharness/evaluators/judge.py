"""LLM-as-judge rubric scorer.

Each case carries its own criteria. The judge model receives the task input, the
reference output, the candidate output and the numbered criteria, and returns a
pass/fail verdict with reasoning for each criterion. The score is the fraction of
criteria passed; ``passed`` requires all of them.

Choices (rationale in ARCHITECTURE.md):
- Binary verdicts per criterion rather than a 1-10 scale: easier to check against
  human labels and less sensitive to scale drift between judge models.
- Reasoning comes before the verdict in both the prompt and the schema.
- Output that fails schema validation scores 0 without a judge call: no tokens are
  spent grading output the product would reject anyway.
- Judge failures (outage, malformed verdicts) raise EvaluatorError, which the runner
  records separately, so a judge outage never looks like a model regression.
"""

import asyncio
import json
import random
import re
from typing import Any, Literal

from pydantic import Field, JsonValue, ValidationError

from evalharness.evaluators._output import summarise, validated_output
from evalharness.evaluators.base import EvaluatorError
from evalharness.jsonutil import canonical_json, inline_schema_refs, parse_output
from evalharness.prompts import PromptTemplate, escape_for_tag
from evalharness.providers.base import GenerationRequest, Provider
from evalharness.providers.mock import Responder
from evalharness.providers.retry import ProviderCallError, RetryPolicy, Sleep, call_with_retries
from evalharness.schemas import (
    EvalCase,
    EvalResult,
    NonBlankStr,
    Score,
    StrictModel,
    TargetConfig,
    validation_messages,
)
from evalharness.tasks import TaskRegistry

RUBRIC_PROMPT = "evaluators/prompts/rubric_judge.md"
NO_REFERENCE = "(none provided)"
_TAGS = ("task_input", "reference_output", "candidate_output", "criteria", "criterion")


class CriterionVerdict(StrictModel):
    criterion_id: int = Field(ge=1)
    reasoning: NonBlankStr
    verdict: Literal["pass", "fail"]


class RubricVerdicts(StrictModel):
    verdicts: list[CriterionVerdict] = Field(min_length=1)


VERDICT_SCHEMA: dict[str, JsonValue] = inline_schema_refs(RubricVerdicts.model_json_schema())


def _escape(text: str) -> str:
    for tag in _TAGS:
        text = escape_for_tag(tag, text)
    return text


def _json_block(value: Any) -> str:
    return _escape(json.dumps(value, indent=2, ensure_ascii=False))


class RubricJudge:
    name = "rubric-judge"

    def __init__(
        self,
        provider: Provider,
        registry: TaskRegistry,
        *,
        retry: RetryPolicy | None = None,
        prompt: PromptTemplate | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        seed: int | None = None,
        sleep: Sleep = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._retry = retry or RetryPolicy()
        self._prompt = prompt or PromptTemplate.packaged(RUBRIC_PROMPT)
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._seed = seed
        self._sleep = sleep
        self._rng = rng

    @property
    def config(self) -> TargetConfig:
        params: dict[str, JsonValue] = {"max_attempts": self._retry.max_attempts}
        if self._temperature is not None:
            params["temperature"] = self._temperature
        if self._max_output_tokens is not None:
            params["max_output_tokens"] = self._max_output_tokens
        if self._seed is not None:
            params["seed"] = self._seed
        return TargetConfig(
            provider=self._provider.name,
            model=self._provider.model,
            prompt_version=self._prompt.version,
            params=params,
        )

    async def evaluate(self, case: EvalCase, result: EvalResult) -> Score | None:
        if result.status != "ok" or not case.criteria:
            return None
        output = validated_output(self._registry, case, result.raw_output)
        if output is None:
            return Score(
                evaluator=self.name,
                value=0.0,
                passed=False,
                reason="output failed schema validation; judge not called",
            )
        request = self._request(case, output.value)
        try:
            response, attempts = await call_with_retries(
                lambda: self._provider.generate(request),
                self._retry,
                sleep=self._sleep,
                rng=self._rng,
            )
        except ProviderCallError as exc:
            raise EvaluatorError(f"judge call failed: {exc}") from exc

        verdicts = _parse_verdicts(response.text, len(case.criteria))
        n_passed = sum(v.verdict == "pass" for v in verdicts)
        details: dict[str, JsonValue] = {
            "verdicts": [
                {
                    "criterion_id": v.criterion_id,
                    "criterion": case.criteria[v.criterion_id - 1],
                    "reasoning": v.reasoning,
                    "verdict": v.verdict,
                }
                for v in verdicts
            ],
            "attempts": attempts,
            "judge_model": response.model,
            "judge_latency_ms": response.latency_ms,
            "judge_usage": None if response.usage is None else response.usage.model_dump(),
        }
        return Score(
            evaluator=self.name,
            value=n_passed / len(verdicts),
            passed=n_passed == len(verdicts),
            reason=f"{n_passed}/{len(verdicts)} criteria passed",
            details=details,
        )

    def _request(self, case: EvalCase, candidate: dict[str, Any]) -> GenerationRequest:
        criteria = "\n".join(
            f'<criterion id="{i}">{_escape(text)}</criterion>'
            for i, text in enumerate(case.criteria, start=1)
        )
        reference = (
            NO_REFERENCE if case.reference_output is None else _json_block(case.reference_output)
        )
        system, user = self._prompt.render(
            task=case.task,
            task_input=_json_block(case.input),
            reference_output=reference,
            candidate_output=_json_block(candidate),
            criteria=criteria,
        )
        return GenerationRequest(
            system=system,
            user=user,
            response_schema=VERDICT_SCHEMA,
            temperature=self._temperature,
            max_output_tokens=self._max_output_tokens,
            seed=self._seed,
            metadata={"case_id": case.id, "role": self.name},
        )


def _parse_verdicts(text: str, n_criteria: int) -> list[CriterionVerdict]:
    parsed = parse_output(text)
    if parsed.value is None:
        raise EvaluatorError(f"invalid verdict from judge: {parsed.error}")
    try:
        verdicts = RubricVerdicts.model_validate(parsed.value).verdicts
    except ValidationError as exc:
        reason = summarise(validation_messages(exc))
        raise EvaluatorError(f"invalid verdict from judge: {reason}") from None
    ids = sorted(v.criterion_id for v in verdicts)
    expected = list(range(1, n_criteria + 1))
    if ids != expected:
        raise EvaluatorError(
            f"expected exactly one verdict for each of criteria {expected}, got {ids}"
        )
    return sorted(verdicts, key=lambda v: v.criterion_id)


def _block_json(user: str, tag: str) -> Any:
    match = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", user, re.DOTALL)
    try:
        return json.loads(match.group(1)) if match else None
    except json.JSONDecodeError:
        return None


def mock_rubric_responder() -> Responder:
    """Offline stand-in for a judge model, for CI and pipeline self-tests.

    It reads the real rubric prompt and passes every criterion if and only if the
    candidate equals the reference (canonical JSON); otherwise it fails them all.
    It exercises the full judge path; its scores say nothing about output quality.
    """

    def respond(request: GenerationRequest) -> str:
        reference = _block_json(request.user, "reference_output")
        candidate = _block_json(request.user, "candidate_output")
        same = reference is not None and canonical_json(reference) == canonical_json(candidate)
        reasoning = (
            "mock judge: candidate matches the reference"
            if same
            else "mock judge: candidate differs from the reference"
        )
        ids = [int(i) for i in re.findall(r'<criterion id="(\d+)">', request.user)]
        verdict = "pass" if same else "fail"
        return json.dumps(
            {
                "verdicts": [
                    {"criterion_id": i, "reasoning": reasoning, "verdict": verdict} for i in ids
                ]
            }
        )

    return respond
