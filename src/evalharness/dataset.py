"""Load and validate JSONL golden datasets.

A dataset is one ``.jsonl`` file, or a directory of them (read in sorted order,
non-recursively). Each non-blank line is one :class:`EvalCase`.

Loading is all-or-nothing: every problem in every file is collected (with file,
line and case id) and raised together as a :class:`DatasetError`, so a broken
dataset is fixed in one pass rather than one error at a time.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from pydantic import ValidationError

from evalharness.schemas import DatasetRef, EvalCase, StrictModel
from evalharness.tasks import TaskRegistry, UnknownTaskError, default_registry

_BOM = b"\xef\xbb\xbf"


@dataclass(frozen=True, slots=True)
class DatasetIssue:
    path: Path
    line: int | None
    message: str
    case_id: str | None = None

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line is not None else str(self.path)
        who = f" [{self.case_id}]" if self.case_id else ""
        return f"{where}{who}: {self.message}"


class DatasetError(ValueError):
    """A dataset failed validation. ``issues`` holds every problem found."""

    MAX_SHOWN = 20

    def __init__(self, issues: Sequence[DatasetIssue]) -> None:
        if not issues:
            raise ValueError("DatasetError requires at least one issue")
        self.issues: tuple[DatasetIssue, ...] = tuple(issues)
        super().__init__(self._render())

    def _render(self) -> str:
        lines = [f"dataset failed validation with {len(self.issues)} issue(s):"]
        lines += [f"  {issue}" for issue in self.issues[: self.MAX_SHOWN]]
        if (hidden := len(self.issues) - self.MAX_SHOWN) > 0:
            lines.append(f"  ... and {hidden} more")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    sha256: str
    files: tuple[Path, ...]
    cases: tuple[EvalCase, ...]

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(sorted({c.task for c in self.cases}))

    def get(self, case_id: str) -> EvalCase:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)

    def by_task(self, task: str) -> tuple[EvalCase, ...]:
        return tuple(c for c in self.cases if c.task == task)

    def ref(self) -> DatasetRef:
        return DatasetRef(name=self.name, sha256=self.sha256, n_cases=len(self.cases))


class DatasetStats(StrictModel):
    name: str
    sha256: str
    n_cases: int
    n_with_reference: int
    by_task: dict[str, int]
    by_tag: dict[str, int]
    by_provenance: dict[str, int]


def compute_stats(dataset: Dataset) -> DatasetStats:
    return DatasetStats(
        name=dataset.name,
        sha256=dataset.sha256,
        n_cases=len(dataset),
        n_with_reference=sum(c.reference_output is not None for c in dataset),
        by_task=dict(sorted(Counter(c.task for c in dataset).items())),
        by_tag=dict(sorted(Counter(t for c in dataset for t in c.tags).items())),
        by_provenance=dict(sorted(Counter(c.provenance for c in dataset).items())),
    )


def load_dataset(
    path: str | Path,
    *,
    registry: TaskRegistry | None = None,
    name: str | None = None,
) -> Dataset:
    """Load, validate and content-hash a dataset file or directory.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        DatasetError: anything about the content is invalid.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"dataset path does not exist: {root}")
    registry = registry if registry is not None else default_registry()
    files = _discover_files(root)

    issues: list[DatasetIssue] = []
    cases: list[EvalCase] = []
    canonical: dict[str, str] = {}
    first_seen: dict[str, tuple[Path, int]] = {}

    for file in files:
        for lineno, text in _read_lines(file, issues):
            case_issues, case, raw = _parse_case(file, lineno, text, registry)
            if case is None or raw is None:
                issues.extend(case_issues)
                continue
            if case.id in first_seen:
                first = ":".join(map(str, first_seen[case.id]))
                message = f"duplicate case id '{case.id}' (first defined at {first})"
                issues.append(DatasetIssue(file, lineno, message, case.id))
                continue
            first_seen[case.id] = (file, lineno)
            cases.append(case)
            canonical[case.id] = _canonical_json(raw)

    if not cases and not issues:
        issues.append(DatasetIssue(root, None, "dataset contains no cases"))
    if issues:
        raise DatasetError(issues)

    return Dataset(
        name=name or (root.stem if root.is_file() else root.name),
        sha256=_content_hash(canonical),
        files=tuple(files),
        cases=tuple(cases),
    )


def _discover_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files = sorted(p for p in root.glob("*.jsonl") if p.is_file())
    if not files:
        raise DatasetError([DatasetIssue(root, None, "directory contains no .jsonl files")])
    return files


def _read_lines(path: Path, issues: list[DatasetIssue]) -> Iterator[tuple[int, str]]:
    """Yield (1-based line number, text) for each non-blank line; record decode errors."""
    data = path.read_bytes()
    if data.startswith(_BOM):
        data = data[len(_BOM) :]
    for lineno, raw in enumerate(data.split(b"\n"), start=1):
        if not raw.strip():
            continue
        try:
            yield lineno, raw.decode("utf-8")  # JSON treats a trailing \r as whitespace
        except UnicodeDecodeError as exc:
            issues.append(DatasetIssue(path, lineno, f"invalid UTF-8 at byte {exc.start}"))


def _parse_case(
    path: Path, lineno: int, text: str, registry: TaskRegistry
) -> tuple[list[DatasetIssue], EvalCase | None, dict[str, Any] | None]:
    def issue(message: str, case_id: str | None = None) -> DatasetIssue:
        return DatasetIssue(path, lineno, message, case_id)

    try:
        raw = json.loads(
            text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        return [issue(f"invalid JSON: {exc.msg} (column {exc.colno})")], None, None
    except ValueError as exc:  # raised by our hooks
        return [issue(f"invalid JSON: {exc}")], None, None
    except RecursionError:
        return [issue("invalid JSON: nested too deeply")], None, None

    if not isinstance(raw, dict):
        return [issue(f"expected a JSON object, got {type(raw).__name__}")], None, None

    raw_id = raw.get("id")
    case_id = raw_id if isinstance(raw_id, str) else None
    try:
        case = EvalCase.model_validate(raw)
    except ValidationError as exc:
        return [issue(m, case_id) for m in _format_errors(exc)], None, None

    try:
        spec = registry.get(case.task)
    except UnknownTaskError as exc:
        return [issue(str(exc), case.id)], None, None

    problems: list[DatasetIssue] = []
    try:
        spec.validate_input(case.input)
    except ValidationError as exc:
        problems += [issue(m, case.id) for m in _format_errors(exc, prefix="input")]
    if case.reference_output is not None:
        try:
            spec.validate_output(case.reference_output)
        except ValidationError as exc:
            problems += [issue(m, case.id) for m in _format_errors(exc, prefix="reference_output")]
    if problems:
        return problems, None, None
    return [], case, raw


def _format_errors(exc: ValidationError, prefix: str | None = None) -> list[str]:
    messages = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in ((prefix,) if prefix else ()) + tuple(err["loc"]))
        messages.append(f"{loc or '(root)'}: {err['msg']}")
    return messages


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key '{key}'")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard constant {token} is not valid JSON")


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _content_hash(canonical_by_id: dict[str, str]) -> str:
    """Hash of the *semantic* content: independent of formatting, key order, case
    order and file layout, but sensitive to any change in any value."""
    digest = hashlib.sha256()
    for case_id in sorted(canonical_by_id):
        digest.update(canonical_by_id[case_id].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
