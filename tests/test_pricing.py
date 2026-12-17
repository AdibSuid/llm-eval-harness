"""List-price cost estimates from a sourced price table."""

import datetime as dt
from pathlib import Path

import pytest

from evalharness.pricing import ModelPrice, PriceTable
from evalharness.schemas import TokenUsage

PRICE = ModelPrice(
    provider="gemini",
    model="gemini-4-hydrogen",
    input_usd_per_mtok=1.50,
    output_usd_per_mtok=7.50,
    source="https://ai.google.dev/gemini-api/docs/pricing",
    as_of=dt.date(2026, 12, 17),
)


def test_cost_is_tokens_times_list_price() -> None:
    table = PriceTable([PRICE])
    usage = TokenUsage(input_tokens=2_000, output_tokens=1_000)

    cost = table.cost_usd("gemini", "gemini-4-hydrogen", usage)

    assert cost == pytest.approx(2_000 * 1.50 / 1e6 + 1_000 * 7.50 / 1e6)


def test_estimated_usage_is_never_priced() -> None:
    usage = TokenUsage(input_tokens=2_000, output_tokens=1_000, source="estimated")

    assert PriceTable([PRICE]).cost_usd("gemini", "gemini-4-hydrogen", usage) is None


def test_unknown_model_or_missing_usage_has_no_cost() -> None:
    table = PriceTable([PRICE])
    usage = TokenUsage(input_tokens=1, output_tokens=1)

    assert table.cost_usd("gemini", "gemini-9-unobtanium", usage) is None
    assert table.cost_usd("gemini", "gemini-4-hydrogen", None) is None


def test_rejects_duplicate_entries() -> None:
    with pytest.raises(ValueError, match="duplicate price"):
        PriceTable([PRICE, PRICE])


def test_loads_toml(tmp_path: Path) -> None:
    path = tmp_path / "prices.toml"
    path.write_text(
        '[[price]]\nprovider = "openai-compat"\nmodel = "m"\ninput_usd_per_mtok = 1.0\n'
        'output_usd_per_mtok = 2.0\nsource = "https://example.com/pricing"\nas_of = 2026-12-01\n'
    )

    table = PriceTable.load(path)

    assert table.get("openai-compat", "m") is not None


def test_invalid_toml_entry_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "prices.toml"
    path.write_text('[[price]]\nprovider = "gemini"\nmodel = "m"\n')

    with pytest.raises(ValueError, match="input_usd_per_mtok"):
        PriceTable.load(path)


def test_shipped_table_has_sourced_gemini_4_prices() -> None:
    table = PriceTable.default()

    for model in ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"):
        price = table.get("gemini", model)
        assert price is not None, model
        assert price.source.startswith("https://")
        assert price.as_of == dt.date(2026, 12, 17)
