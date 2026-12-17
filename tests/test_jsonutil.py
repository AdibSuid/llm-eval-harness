"""Parsing raw model text into a JSON object: normalise trivially, never repair."""

import json

import pytest

from evalharness.jsonutil import canonical_json, inline_schema_refs, parse_output, strict_loads
from evalharness.tasks.secondbrain import DailyPlan


class TestParseOutput:
    def test_plain_json_object(self) -> None:
        parsed = parse_output('{"a": 1}')

        assert (parsed.value, parsed.error, parsed.fence_stripped) == ({"a": 1}, None, False)

    @pytest.mark.parametrize(
        "raw", ['```json\n{"a": 1}\n```', '```\n{"a": 1}\n```', '  \n```JSON\n{"a": 1}\n```\n  ']
    )
    def test_strips_a_single_surrounding_code_fence(self, raw: str) -> None:
        parsed = parse_output(raw)

        assert parsed.value == {"a": 1}
        assert parsed.fence_stripped is True

    @pytest.mark.parametrize(
        "raw",
        [
            'Here you go:\n```json\n{"a": 1}\n```',
            '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```',
            '{"a": 1} trailing words',
        ],
    )
    def test_does_not_repair_or_extract_from_surrounding_text(self, raw: str) -> None:
        parsed = parse_output(raw)

        assert parsed.value is None
        assert parsed.error is not None
        assert parsed.error.startswith("invalid JSON")

    @pytest.mark.parametrize("raw", [None, "", "   \n"])
    def test_empty_output(self, raw: str | None) -> None:
        assert parse_output(raw).error == "empty output"

    def test_rejects_non_object_json(self) -> None:
        assert parse_output("[1, 2]").error == "expected a JSON object, got list"

    @pytest.mark.parametrize(
        ("raw", "message"),
        [('{"a": 1, "a": 2}', "duplicate key 'a'"), ('{"a": NaN}', "NaN")],
    )
    def test_rejects_ambiguous_json(self, raw: str, message: str) -> None:
        error = parse_output(raw).error

        assert error is not None
        assert message in error

    def test_reports_deeply_nested_json(self) -> None:
        assert parse_output("[" * 100_000).error == "invalid JSON: nested too deeply"


def test_strict_loads_returns_python_values() -> None:
    assert strict_loads('{"a": [1, true, null]}') == {"a": [1, True, None]}


def test_canonical_json_is_key_order_independent() -> None:
    assert (
        canonical_json({"b": 1, "a": "é"})
        == canonical_json({"a": "é", "b": 1})
        == '{"a":"é","b":1}'
    )


class TestInlineSchemaRefs:
    def test_inlines_defs_and_keeps_sibling_keywords(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "item": {"$ref": "#/$defs/Item", "description": "the item"},
                "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}},
            },
            "$defs": {"Item": {"type": "object", "properties": {"text": {"type": "string"}}}},
        }

        inlined = inline_schema_refs(schema)

        item = {"type": "object", "properties": {"text": {"type": "string"}}}
        assert inlined == {
            "type": "object",
            "properties": {
                "item": {**item, "description": "the item"},
                "items": {"type": "array", "items": item},
            },
        }
        assert "$defs" in schema  # input not mutated

    def test_pydantic_schemas_come_out_ref_free(self) -> None:
        text = json.dumps(inline_schema_refs(DailyPlan.model_json_schema()))

        assert "$ref" not in text
        assert "$defs" not in text

    @pytest.mark.parametrize(
        ("schema", "message"),
        [
            (
                {"$ref": "#/$defs/Node", "$defs": {"Node": {"items": {"$ref": "#/$defs/Node"}}}},
                "recursive",
            ),
            ({"$ref": "https://example.com/schema.json"}, "unsupported \\$ref"),
            ({"$ref": "#/$defs/Missing", "$defs": {}}, "unsupported \\$ref"),
        ],
    )
    def test_rejects_refs_it_cannot_inline(self, schema: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            inline_schema_refs(schema)
