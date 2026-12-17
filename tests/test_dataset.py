"""Tests for the JSONL golden-dataset loader."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from evalharness.dataset import DatasetError, DatasetIssue, compute_stats, load_dataset
from evalharness.schemas import DatasetRef
from evalharness.tasks import TaskRegistry, TaskSpec
from tests.conftest import CaseFactory, JsonlWriter


def only_issue(exc: pytest.ExceptionInfo[DatasetError]) -> DatasetIssue:
    assert len(exc.value.issues) == 1, exc.value.issues
    return exc.value.issues[0]


class TestHappyPath:
    def test_loads_cases_in_file_order(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("golden.jsonl", [make_case(id="b"), make_case(id="a")])

        ds = load_dataset(path)

        assert [c.id for c in ds] == ["b", "a"]
        assert len(ds) == 2
        assert ds.name == "golden"
        assert ds.files == (path,)

    def test_loads_directory_files_in_sorted_order_ignoring_non_jsonl(
        self, tmp_path: Path, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        write_jsonl("suite/b.jsonl", [make_case(id="from-b")])
        write_jsonl("suite/a.jsonl", [make_case(id="from-a")])
        (tmp_path / "suite" / "README.md").write_text("not data")

        ds = load_dataset(tmp_path / "suite")

        assert [c.id for c in ds] == ["from-a", "from-b"]
        assert ds.name == "suite"
        assert [f.name for f in ds.files] == ["a.jsonl", "b.jsonl"]

    def test_explicit_name_overrides_default(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("golden.jsonl", [make_case()])

        assert load_dataset(path, name="secondbrain-v1").name == "secondbrain-v1"

    def test_accepts_str_paths(self, write_jsonl: JsonlWriter, make_case: CaseFactory) -> None:
        path = write_jsonl("golden.jsonl", [make_case()])

        assert len(load_dataset(str(path))) == 1

    def test_skips_blank_and_whitespace_only_lines(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("g.jsonl", ["", json.dumps(make_case(id="a")), "   \t", ""])

        assert [c.id for c in load_dataset(path)] == ["a"]

    def test_accepts_crlf_line_endings(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("g.jsonl", [make_case(id="a"), make_case(id="b")], newline="\r\n")

        assert [c.id for c in load_dataset(path)] == ["a", "b"]

    def test_accepts_utf8_byte_order_mark(self, tmp_path: Path, make_case: CaseFactory) -> None:
        path = tmp_path / "g.jsonl"
        path.write_bytes(b"\xef\xbb\xbf" + json.dumps(make_case()).encode())

        assert len(load_dataset(path)) == 1

    def test_preserves_non_ascii_text(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        title = "Pekeliling Dalaman — Persediaan Audit"
        case = make_case(input={"document_title": title, "pages": ["(a) kemas kini aset"]})
        path = write_jsonl("g.jsonl", [json.dumps(case, ensure_ascii=False)])

        assert load_dataset(path).get("case-001").input["document_title"] == title

    def test_lookup_helpers(self, write_jsonl: JsonlWriter, make_case: CaseFactory) -> None:
        email_case = make_case(
            id="e1",
            task="email_reply_draft",
            input={
                "user_name": "Aisyah",
                "thread": [
                    {
                        "sender": "a@example.com",
                        "sent_at": "2027-01-11T09:00:00+08:00",
                        "subject": "Hi",
                        "body": "Hello",
                    }
                ],
            },
            reference_output=None,
        )
        path = write_jsonl("g.jsonl", [make_case(id="c1"), email_case, make_case(id="c2")])

        ds = load_dataset(path)

        assert ds.tasks == ("email_reply_draft", "pdf_checklist_extraction")
        assert [c.id for c in ds.by_task("pdf_checklist_extraction")] == ["c1", "c2"]
        assert ds.by_task("daily_plan_schedule") == ()
        assert ds.get("e1").task == "email_reply_draft"
        with pytest.raises(KeyError, match="no-such-case"):
            ds.get("no-such-case")

    def test_ref_identifies_the_dataset(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        ds = load_dataset(write_jsonl("g.jsonl", [make_case()]))

        assert ds.ref() == DatasetRef(name="g", sha256=ds.sha256, n_cases=1)

    def test_uses_the_supplied_registry(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        class Echo(BaseModel):
            text: str

        registry = TaskRegistry([TaskSpec("echo", "repeat input", Echo, Echo)])
        case = make_case(task="echo", input={"text": "hi"}, reference_output={"text": "hi"})

        ds = load_dataset(write_jsonl("g.jsonl", [case]), registry=registry)

        assert ds.get("case-001").task == "echo"


class TestContentHash:
    def test_is_a_hex_sha256(self, write_jsonl: JsonlWriter, make_case: CaseFactory) -> None:
        sha = load_dataset(write_jsonl("g.jsonl", [make_case()])).sha256

        assert len(sha) == 64
        assert int(sha, 16) >= 0

    def test_ignores_formatting_key_order_and_case_order(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        a, b = make_case(id="a"), make_case(id="b")
        compact = write_jsonl("one.jsonl", [a, b])
        reordered = write_jsonl(
            "two.jsonl",
            [json.dumps(dict(reversed(b.items())), indent=None, separators=(" , ", " : ")), a],
        )

        assert load_dataset(compact).sha256 == load_dataset(reordered).sha256

    def test_ignores_how_cases_are_split_across_files(
        self, tmp_path: Path, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        single = write_jsonl("single.jsonl", [make_case(id="a"), make_case(id="b")])
        write_jsonl("split/x.jsonl", [make_case(id="b")])
        write_jsonl("split/y.jsonl", [make_case(id="a")])

        assert load_dataset(single).sha256 == load_dataset(tmp_path / "split").sha256

    def test_changes_when_any_value_changes(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        before = write_jsonl("before.jsonl", [make_case()])
        after = write_jsonl("after.jsonl", [make_case(criteria=["A different rubric line"])])

        assert load_dataset(before).sha256 != load_dataset(after).sha256


class TestLineLevelErrors:
    def test_malformed_json_reports_file_and_line(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl("g.jsonl", [make_case(id="a"), '{"id": "b",'])

        with pytest.raises(DatasetError) as exc:
            load_dataset(path)

        issue = only_issue(exc)
        assert (issue.path, issue.line) == (path, 2)
        assert "invalid JSON" in issue.message
        assert str(issue).startswith(f"{path}:2: invalid JSON")

    def test_rejects_non_object_lines(self, write_jsonl: JsonlWriter) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ["[1, 2]"]))

        assert "expected a JSON object, got list" in only_issue(exc).message

    def test_rejects_duplicate_json_keys(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        line = json.dumps(make_case())[:-1] + ', "provenance": "human_authored"}'

        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", [line]))

        assert "duplicate key 'provenance'" in only_issue(exc).message

    def test_rejects_nan_and_infinity(self, write_jsonl: JsonlWriter) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ['{"x": NaN}', '{"x": -Infinity}']))

        messages = [i.message for i in exc.value.issues]
        assert any("NaN" in m for m in messages)
        assert any("-Infinity" in m for m in messages)

    def test_rejects_pathologically_nested_json(self, write_jsonl: JsonlWriter) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ["[" * 100_000 + "]" * 100_000]))

        assert "nested too deeply" in only_issue(exc).message

    def test_reports_invalid_utf8_with_line_number(
        self, tmp_path: Path, make_case: CaseFactory
    ) -> None:
        path = tmp_path / "g.jsonl"
        path.write_bytes(json.dumps(make_case()).encode() + b"\n" + b'{"id": "\xff"}\n')

        with pytest.raises(DatasetError) as exc:
            load_dataset(path)

        issue = only_issue(exc)
        assert issue.line == 2
        assert "invalid UTF-8" in issue.message

    def test_schema_errors_name_the_field_and_case(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        case = make_case(id="no-provenance")
        del case["provenance"]

        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", [case]))

        issue = only_issue(exc)
        assert issue.message.startswith("provenance: Field required")
        assert issue.case_id == "no-provenance"
        assert "[no-provenance]" in str(issue)

    def test_unknown_task_lists_registered_tasks(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", [make_case(task="summarise_meeting")]))

        message = only_issue(exc).message
        assert "unknown task 'summarise_meeting'" in message
        assert "pdf_checklist_extraction" in message

    def test_invalid_task_input_is_reported_under_input(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        case = make_case(input={"document_title": "SOP", "pages": []})

        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", [case]))

        assert only_issue(exc).message.startswith("input.pages:")

    def test_invalid_reference_output_is_reported_with_full_path(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        bad = {"title": "SOP", "items": [{"text": "Lock", "due_date": "08/01/2027"}]}

        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", [make_case(reference_output=bad)]))

        assert only_issue(exc).message.startswith("reference_output.items.0.due_date:")

    def test_duplicate_ids_point_at_first_definition(
        self, tmp_path: Path, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        first = write_jsonl("suite/a.jsonl", [make_case(id="dup")])
        second = write_jsonl("suite/b.jsonl", [make_case(id="other"), make_case(id="dup")])

        with pytest.raises(DatasetError) as exc:
            load_dataset(tmp_path / "suite")

        issue = only_issue(exc)
        assert (issue.path, issue.line) == (second, 2)
        assert f"duplicate case id 'dup' (first defined at {first}:1)" in issue.message


class TestIssueAggregation:
    def test_collects_every_issue_before_raising(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        rows: list[dict[str, object] | str] = [
            "not json",
            make_case(id="ok"),
            make_case(id="BAD ID"),
            make_case(id="x", task="nope"),
        ]

        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", rows))

        assert [i.line for i in exc.value.issues] == [1, 3, 4]

    def test_message_truncates_long_issue_lists(self, write_jsonl: JsonlWriter) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ["oops"] * 25))

        text = str(exc.value)
        assert text.startswith("dataset failed validation with 25 issue(s):")
        assert text.rstrip().endswith("... and 5 more")

    @pytest.mark.parametrize("n_issues", [1, 20])
    def test_message_lists_every_issue_when_within_limit(
        self, write_jsonl: JsonlWriter, n_issues: int
    ) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ["oops"] * n_issues))

        text = str(exc.value)
        assert "more" not in text
        assert text.count("invalid JSON") == n_issues

    def test_message_truncates_one_past_limit(self, write_jsonl: JsonlWriter) -> None:
        with pytest.raises(DatasetError) as exc:
            load_dataset(write_jsonl("g.jsonl", ["oops"] * 21))

        assert str(exc.value).rstrip().endswith("... and 1 more")

    def test_error_requires_at_least_one_issue(self) -> None:
        with pytest.raises(ValueError, match="at least one issue"):
            DatasetError([])


class TestFileLevelErrors:
    def test_missing_path_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_dataset(tmp_path / "nope.jsonl")

    def test_empty_file_is_an_error(self, write_jsonl: JsonlWriter) -> None:
        path = write_jsonl("g.jsonl", ["", "  "])

        with pytest.raises(DatasetError) as exc:
            load_dataset(path)

        issue = only_issue(exc)
        assert issue.line is None
        assert "contains no cases" in issue.message

    def test_directory_without_jsonl_files_is_an_error(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").write_text("hello")

        with pytest.raises(DatasetError) as exc:
            load_dataset(tmp_path)

        assert "no .jsonl files" in only_issue(exc).message


class TestStats:
    def test_counts_by_task_tag_and_provenance(
        self, write_jsonl: JsonlWriter, make_case: CaseFactory
    ) -> None:
        path = write_jsonl(
            "g.jsonl",
            [
                make_case(id="a", tags=["edge-case", "ocr-noise"]),
                make_case(id="b", tags=["edge-case"], provenance="human_authored"),
                make_case(id="c", tags=[], reference_output=None),
            ],
        )
        ds = load_dataset(path)

        stats = compute_stats(ds)

        assert stats.name == "g"
        assert stats.sha256 == ds.sha256
        assert stats.n_cases == 3
        assert stats.n_with_reference == 2
        assert stats.by_task == {"pdf_checklist_extraction": 3}
        assert stats.by_tag == {"edge-case": 2, "ocr-noise": 1}
        assert stats.by_provenance == {"human_authored": 1, "synthetic": 2}
