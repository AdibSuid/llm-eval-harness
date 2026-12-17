"""The shipped Groq config and what it sends to Groq's OpenAI-compatible API, offline."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import JsonValue

from evalharness.config import ConfigError, build_judge, build_target, load_config
from evalharness.dataset import load_dataset
from evalharness.pricing import PriceTable
from evalharness.providers.base import GenerationRequest
from evalharness.schemas import TokenUsage

pytestmark = pytest.mark.anyio

REPO = Path(__file__).resolve().parents[1]
GROQ = REPO / "configs" / "secondbrain.groq.toml"
ENV = {"GROQ_API_KEY": "test-key"}
SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"a": {"type": "string"}}}


def test_config_pins_small_target_and_large_judge() -> None:
    config = load_config(GROQ).config

    assert config.run.concurrency == 1
    assert (config.target.provider, config.target.model) == ("openai-compat", "openai/gpt-oss-20b")
    assert config.judge is not None
    assert (config.judge.provider, config.judge.model) == ("openai-compat", "openai/gpt-oss-120b")
    for spec in (config.target, config.judge):
        assert spec.base_url == "https://api.groq.com/openai/v1"
        assert spec.api_key_env == "GROQ_API_KEY"
        assert spec.params()["schema_mode"] == "json_schema"
        assert spec.seed is None
        # Reasoning tokens share this budget, so it is set rather than left to the server.
        assert spec.max_output_tokens == 4096
        # Per-minute token limits answer 429 with retry-after in seconds; waits up to a
        # minute are worth taking, longer ones (a daily limit) are not.
        assert spec.retry.max_delay_s == 60
    assert config.target.temperature is None
    assert config.judge.temperature == 0.0


def test_groq_list_prices() -> None:
    prices = PriceTable.default()
    million_each = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)

    small = prices.cost_usd("openai-compat", "openai/gpt-oss-20b", million_each)
    large = prices.cost_usd("openai-compat", "openai/gpt-oss-120b", million_each)

    assert small == pytest.approx(0.17 + 0.36)
    assert large == pytest.approx(0.33 + 0.71)


def _completion(model: str, message: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


async def test_requests_reach_groq_in_the_configured_shape() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=_completion(model, {"role": "assistant", "content": "{}"}))

    loaded = load_config(GROQ)
    config = loaded.config
    assert config.judge is not None
    dataset = load_dataset(loaded.dataset_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        target = build_target(config.target, env=ENV, dataset=dataset, http_client=client)
        judge = build_judge(config.judge, env=ENV, http_client=client)
        for provider, spec in ((target, config.target), (judge, config.judge)):
            await provider.generate(
                GenerationRequest(
                    system="s",
                    user="u",
                    response_schema=SCHEMA,
                    temperature=spec.temperature,
                    max_output_tokens=spec.max_output_tokens,
                )
            )

    bodies = [json.loads(r.content) for r in sent]
    assert [b["model"] for b in bodies] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    for request, body in zip(sent, bodies, strict=True):
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": SCHEMA, "strict": False},
        }
        assert body["max_tokens"] == 4096
        assert "seed" not in body
    assert "temperature" not in bodies[0]
    assert bodies[1]["temperature"] == 0.0


async def test_reasoning_returned_beside_the_answer_is_not_part_of_the_output() -> None:
    # GPT-OSS models on Groq return their reasoning in message.reasoning by default.
    message = {"role": "assistant", "content": '{"a": "x"}', "reasoning": "Think first."}

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("openai/gpt-oss-20b", message))

    loaded = load_config(GROQ)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        target = build_target(
            loaded.config.target,
            env=ENV,
            dataset=load_dataset(loaded.dataset_path),
            http_client=client,
        )
        response = await target.generate(GenerationRequest(system="s", user="u"))

    assert response.text == '{"a": "x"}'


def test_missing_key_names_the_variable() -> None:
    loaded = load_config(GROQ)

    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        build_target(loaded.config.target, env={}, dataset=load_dataset(loaded.dataset_path))
