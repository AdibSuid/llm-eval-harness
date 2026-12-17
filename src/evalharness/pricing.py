"""List-price cost estimates from a sourced price table.

Every entry carries its source URL and the date it was read. Costs are never
invented: an unknown model, missing usage, or *estimated* (mock) token counts
all give ``None``, which is reported as "unknown", never as $0.
"""

import datetime as dt
import tomllib
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

from evalharness.schemas import FiniteNonNegFloat, NonBlankStr, Slug, StrictModel, TokenUsage


class ModelPrice(StrictModel):
    provider: Slug
    model: NonBlankStr
    input_usd_per_mtok: FiniteNonNegFloat
    output_usd_per_mtok: FiniteNonNegFloat
    source: NonBlankStr
    as_of: dt.date
    notes: str | None = None


class PriceTable:
    def __init__(self, prices: Iterable[ModelPrice]) -> None:
        self._prices: dict[tuple[str, str], ModelPrice] = {}
        for price in prices:
            key = (price.provider, price.model)
            if key in self._prices:
                raise ValueError(f"duplicate price for {key[0]}/{key[1]}")
            self._prices[key] = price

    @classmethod
    def load(cls, path: Path) -> "PriceTable":
        return cls._from_toml(path.read_text(encoding="utf-8"))

    @classmethod
    def default(cls) -> "PriceTable":
        return cls._from_toml(
            resources.files("evalharness").joinpath("pricing.toml").read_text(encoding="utf-8")
        )

    @classmethod
    def _from_toml(cls, text: str) -> "PriceTable":
        entries = tomllib.loads(text).get("price", [])
        return cls(ModelPrice.model_validate(entry) for entry in entries)

    def get(self, provider: str, model: str) -> ModelPrice | None:
        return self._prices.get((provider, model))

    def cost_usd(self, provider: str, model: str, usage: TokenUsage | None) -> float | None:
        price = self.get(provider, model)
        if price is None or usage is None or usage.source != "provider":
            return None
        return (
            usage.input_tokens * price.input_usd_per_mtok
            + usage.output_tokens * price.output_usd_per_mtok
        ) / 1_000_000
