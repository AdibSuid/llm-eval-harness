"""Offline mock provider: deterministic responders for pipeline self-tests."""

import json
from typing import Any

import pytest
from pydantic import JsonValue

from evalharness.providers.base import (
    GenerationRequest,
    PermanentProviderError,
    RateLimitError,
)
from evalharness.providers.mock import (
    CORRUPTIONS,
    DegradedResponder,
    MockProvider,
    ScriptedResponder,
    apply_corruption,
    estimate_tokens,
    reference_responder,
)

REFS: dict[str, dict[str, Any]] = {
    "c1": {"title": "SOP", "items": [{"text": "a"}, {"text": "b"}]},
    "c2": {"subject": "Re: hi", "body": "Thanks, see you Thursday."},
}


def request(case_id: str | None = "c1", user: str = "u" * 40) -> GenerationRequest:
    metadata: dict[str, JsonValue] = {"case_id": case_id} if case_id else {}
    return GenerationRequest(system="s" * 8, user=user, metadata=metadata)


class TestEstimateTokens:
    @pytest.mark.parametrize(("text", "expected"), [("", 0), ("abcd", 1), ("abcde", 2)])
    def test_uses_four_characters_per_token(self, text: str, expected: int) -> None:
        assert estimate_tokens(text) == expected


@pytest.mark.anyio
class TestMockProvider:
    async def test_reference_responder_returns_reference_json(self) -> None:
        provider = MockProvider(reference_responder(REFS))

        response = await provider.generate(request("c1"))

        assert json.loads(response.text) == REFS["c1"]
        assert response.model == "mock"
        assert response.finish_reason == "stop"
        assert response.latency_ms >= 0

    async def test_usage_is_estimated_and_labelled(self) -> None:
        provider = MockProvider(lambda _req: "x" * 12)

        response = await provider.generate(request(user="u" * 40))

        assert response.usage is not None
        assert response.usage.source == "estimated"
        assert response.usage.input_tokens == estimate_tokens("s" * 8 + "u" * 40)
        assert response.usage.output_tokens == 3

    async def test_records_every_request(self) -> None:
        provider = MockProvider(reference_responder(REFS))

        await provider.generate(request("c1"))
        await provider.generate(request("c2"))

        assert [r.metadata["case_id"] for r in provider.calls] == ["c1", "c2"]

    async def test_unknown_case_is_a_permanent_error(self) -> None:
        provider = MockProvider(reference_responder(REFS))

        with pytest.raises(PermanentProviderError, match="no reference output for case 'zzz'"):
            await provider.generate(request("zzz"))

    async def test_missing_case_id_is_a_permanent_error(self) -> None:
        provider = MockProvider(reference_responder(REFS))

        with pytest.raises(PermanentProviderError, match="case_id"):
            await provider.generate(request(None))

    async def test_delay_uses_injected_sleep(self) -> None:
        slept: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)

        provider = MockProvider(lambda _req: "{}", delay_s=2.5, sleep=fake_sleep)

        await provider.generate(request())

        assert slept == [2.5]

    async def test_aclose_is_a_no_op(self) -> None:
        await MockProvider(lambda _req: "{}").aclose()


@pytest.mark.anyio
class TestScriptedResponder:
    async def test_replays_outcomes_in_order(self) -> None:
        provider = MockProvider(ScriptedResponder([RateLimitError("429"), "second"]))

        with pytest.raises(RateLimitError):
            await provider.generate(request())
        assert (await provider.generate(request())).text == "second"

    async def test_exhausted_script_is_an_error(self) -> None:
        provider = MockProvider(ScriptedResponder(["only"]))
        await provider.generate(request())

        with pytest.raises(RuntimeError, match="script exhausted"):
            await provider.generate(request())


class TestCorruptions:
    def test_none_is_unchanged_json(self) -> None:
        assert json.loads(apply_corruption("none", REFS["c1"])) == REFS["c1"]

    def test_code_fence_wraps_valid_json(self) -> None:
        text = apply_corruption("code_fence", REFS["c1"])

        assert text.startswith("```json\n")
        assert text.endswith("\n```")
        assert json.loads(text.removeprefix("```json\n").removesuffix("\n```")) == REFS["c1"]

    def test_truncated_json_is_not_parseable(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            json.loads(apply_corruption("truncated_json", REFS["c1"]))

    def test_missing_field_drops_the_first_key(self) -> None:
        assert json.loads(apply_corruption("missing_field", REFS["c1"])) == {
            "items": REFS["c1"]["items"]
        }

    def test_dropped_item_removes_last_element_of_first_list(self) -> None:
        out = json.loads(apply_corruption("dropped_item", REFS["c1"]))

        assert out == {"title": "SOP", "items": [{"text": "a"}]}

    def test_dropped_item_without_lists_trims_the_longest_string(self) -> None:
        out = json.loads(apply_corruption("dropped_item", REFS["c2"]))

        assert out["subject"] == "Re: hi"
        assert out["body"] == "Thanks, see"

    def test_corruption_does_not_mutate_reference(self) -> None:
        before = json.dumps(REFS["c1"])
        for kind in CORRUPTIONS:
            apply_corruption(kind, REFS["c1"])

        assert json.dumps(REFS["c1"]) == before

    def test_degraded_choice_is_deterministic_per_seed_and_case(self) -> None:
        a, b = DegradedResponder(REFS, seed=1), DegradedResponder(REFS, seed=1)

        assert [a.corruption_for(c) for c in REFS] == [b.corruption_for(c) for c in REFS]
        assert all(a.corruption_for(c) in CORRUPTIONS for c in REFS)

    def test_degraded_seed_changes_the_mix(self) -> None:
        ids = [f"case-{i}" for i in range(50)]
        refs = dict.fromkeys(ids, REFS["c1"])

        mix = {
            seed: [DegradedResponder(refs, seed=seed).corruption_for(i) for i in ids]
            for seed in (0, 1)
        }

        assert mix[0] != mix[1]
        assert {"none", "code_fence", "truncated_json", "missing_field", "dropped_item"} <= set(
            mix[0]
        )

    def test_degraded_responder_applies_its_chosen_corruption(self) -> None:
        responder = DegradedResponder(REFS, seed=3)
        kind = responder.corruption_for("c1")

        assert responder(request("c1")) == apply_corruption(kind, REFS["c1"])


class TestCorruptionEdgeCases:
    def test_unknown_kind_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown corruption 'shuffle'"):
            apply_corruption("shuffle", REFS["c1"])

    def test_dropped_item_skips_empty_lists_and_recurses_into_objects(self) -> None:
        ref: dict[str, JsonValue] = {"a": [], "b": {"c": [1, 2]}}

        assert json.loads(apply_corruption("dropped_item", ref)) == {"a": [], "b": {"c": [1]}}

    def test_dropped_item_leaves_objects_without_lists_or_strings_unchanged(self) -> None:
        assert json.loads(apply_corruption("dropped_item", {"n": 1})) == {"n": 1}


def test_mock_identifies_itself() -> None:
    provider = MockProvider(lambda _req: "{}", model="mock-reference")

    assert (provider.name, provider.model) == ("mock", "mock-reference")
