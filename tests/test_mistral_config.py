"""The shipped Mistral config and what it sends to Mistral's OpenAI-compatible API, offline."""

import json
from pathlib import Path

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
MISTRAL = REPO / "configs" / "secondbrain.mistral.toml"
LIVE_CONFIGS = [
    REPO / "configs" / "secondbrain.gemini.toml",
    MISTRAL,
    REPO / "configs" / "secondbrain.groq.toml",
]
ENV = {"OPENAI_API_KEY": "test-key"}
SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"a": {"type": "string"}}}


def test_config_pins_small_target_and_large_judge() -> None:
    config = load_config(MISTRAL).config

    assert config.run.concurrency == 1
    assert (config.target.provider, config.target.model) == ("openai-compat", "mistral-small-2603")
    assert config.judge is not None
    assert (config.judge.provider, config.judge.model) == ("openai-compat", "mistral-large-4-0")
    for spec in (config.target, config.judge):
        assert spec.base_url == "https://api.mistral.ai/v1"
        assert spec.api_key_env == "OPENAI_API_KEY"
        assert spec.params()["schema_mode"] == "json_schema"
        assert spec.seed is None  # Mistral calls it random_seed; the adapter would send `seed`
    assert config.target.temperature is None
    assert config.judge.temperature == 0.0


@pytest.mark.parametrize("path", LIVE_CONFIGS, ids=lambda p: p.stem)
def test_live_config_models_have_sourced_list_prices(path: Path) -> None:
    config = load_config(path).config
    prices = PriceTable.default()

    for spec in (config.target, config.judge):
        assert spec is not None
        price = prices.get(spec.provider, spec.model)
        assert price is not None, f"{path.name}: no list price for {spec.model}"
        assert price.source.startswith("https://")


def test_mistral_list_prices() -> None:
    prices = PriceTable.default()
    million_each = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)

    small = prices.cost_usd("openai-compat", "mistral-small-2603", million_each)
    large = prices.cost_usd("openai-compat", "mistral-large-4-0", million_each)

    assert small == pytest.approx(0.15 + 0.60)
    assert large == pytest.approx(0.70 + 2.10)


async def test_requests_reach_mistral_in_the_configured_shape() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "model": json.loads(request.content)["model"],
                "choices": [
                    {"message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    loaded = load_config(MISTRAL)
    config = loaded.config
    assert config.judge is not None
    dataset = load_dataset(loaded.dataset_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        target = build_target(config.target, env=ENV, dataset=dataset, http_client=client)
        judge = build_judge(config.judge, env=ENV, http_client=client)
        for provider, spec in ((target, config.target), (judge, config.judge)):
            response = await provider.generate(
                GenerationRequest(
                    system="s", user="u", response_schema=SCHEMA, temperature=spec.temperature
                )
            )
            assert response.usage == TokenUsage(input_tokens=10, output_tokens=5)

    bodies = [json.loads(r.content) for r in sent]
    assert [b["model"] for b in bodies] == ["mistral-small-2603", "mistral-large-4-0"]
    for request, body in zip(sent, bodies, strict=True):
        assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": SCHEMA, "strict": False},
        }
        assert "seed" not in body
    assert "temperature" not in bodies[0]
    assert bodies[1]["temperature"] == 0.0


def test_missing_key_names_the_variable() -> None:
    loaded = load_config(MISTRAL)

    with pytest.raises(ConfigError, match="OPENAI_API_KEY is not set"):
        build_target(loaded.config.target, env={}, dataset=load_dataset(loaded.dataset_path))
