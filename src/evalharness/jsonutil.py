"""Strict JSON parsing shared by the dataset loader and the evaluators.

Model output gets exactly one normalisation: a single markdown code fence wrapping
the whole response is stripped, and the evaluator records that it happened.
Nothing is repaired or extracted from surrounding prose: a lenient parser would
hide exactly the failures an eval exists to catch.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, NoReturn

_FENCE = re.compile(r"\A\s*```[A-Za-z]*[ \t]*\n(.*?)\n[ \t]*```\s*\Z", re.DOTALL)


class JsonParseError(ValueError):
    """Raised by :func:`strict_loads`; the message starts with 'invalid JSON'."""


@dataclass(frozen=True, slots=True)
class ParsedOutput:
    value: dict[str, Any] | None
    error: str | None
    fence_stripped: bool


def strict_loads(text: str) -> Any:
    """``json.loads`` that also rejects duplicate keys and NaN/Infinity."""
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise JsonParseError(f"invalid JSON: {exc.msg} (column {exc.colno})") from None
    except RecursionError:
        raise JsonParseError("invalid JSON: nested too deeply") from None
    except ValueError as exc:  # raised by our hooks
        raise JsonParseError(f"invalid JSON: {exc}") from None


def parse_output(raw: str | None) -> ParsedOutput:
    if raw is None or not raw.strip():
        return ParsedOutput(None, "empty output", fence_stripped=False)
    text, fenced = raw, False
    if match := _FENCE.match(raw):
        text, fenced = match.group(1), True
    try:
        value = strict_loads(text)
    except JsonParseError as exc:
        return ParsedOutput(None, str(exc), fenced)
    if not isinstance(value, dict):
        return ParsedOutput(None, f"expected a JSON object, got {type(value).__name__}", fenced)
    return ParsedOutput(value, None, fenced)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key '{key}'")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard constant {token} is not valid JSON")


def inline_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a JSON Schema with local ``#/$defs/...`` references inlined.

    Provider schema modes support ``$ref`` unevenly, so every schema sent to a model
    is made self-contained. Keywords next to a ``$ref`` (e.g. ``description``) are
    kept and win over the definition's. Recursive or non-local references cannot be
    inlined and raise ``ValueError``; the input is never mutated.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any, stack: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [resolve(item, stack) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" not in node:
            return {key: resolve(value, stack) for key, value in node.items() if key != "$defs"}
        ref = node["$ref"]
        name = ref.removeprefix("#/$defs/") if isinstance(ref, str) else None
        if name is None or name == ref or name not in defs:
            raise ValueError(f"unsupported $ref {ref!r}: only local #/$defs/ references inline")
        if name in stack:
            raise ValueError(f"recursive $ref {ref!r} cannot be inlined")
        siblings = {k: resolve(v, stack) for k, v in node.items() if k != "$ref"}
        return {**resolve(defs[name], (*stack, name)), **siblings}

    resolved: dict[str, Any] = resolve(schema, ())
    return resolved
