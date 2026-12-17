"""Versioned prompt templates.

A template is a Markdown file with two sections, ``<!-- system -->`` then
``<!-- user -->``, using ``string.Template`` placeholders (``$name``; ``$$`` for a
literal dollar). ``string.Template`` is deliberate: JSON examples full of braces
need no escaping, and substituted values are never re-expanded.

The version is a hash of the file's content, so any edit to a prompt shows up in
every run record and a regression can be traced to the exact prompt text.
"""

import hashlib
import json
import re
import string
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

_SECTIONS = re.compile(
    r"\A\s*<!--\s*system\s*-->[ \t]*\n(?P<system>.*?)\n"
    r"[ \t]*<!--\s*user\s*-->[ \t]*\n(?P<user>.*)\Z",
    re.DOTALL,
)
_MARKER = re.compile(r"<!--\s*(system|user)\s*-->")


class PromptError(ValueError):
    """A prompt template is malformed or was rendered with the wrong values."""


def escape_for_tag(tag: str, text: str) -> str:
    """Neutralise closing ``</tag>`` sequences so untrusted text cannot end its block early.

    ``</`` becomes ``<\\/``: inside a JSON string ``\\/`` is a legal escape for ``/``, so
    escaped JSON still parses to the same value.
    """
    closing = re.compile(rf"<(\s*)/(\s*{re.escape(tag)}\s*>)", re.IGNORECASE)
    return closing.sub(r"<\1\\/\2", text)


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    system: str
    user: str
    version: str
    placeholders: frozenset[str]

    @classmethod
    def parse(cls, name: str, text: str) -> "PromptTemplate":
        text = text.replace("\r\n", "\n")
        match = _SECTIONS.match(text)
        markers = _MARKER.findall(text)
        if match is None or markers != ["system", "user"]:
            raise PromptError(
                f"prompt {name!r} must contain a '<!-- system -->' section "
                "followed by a '<!-- user -->' section"
            )
        system, user = match.group("system").strip(), match.group("user").strip()
        placeholders: set[str] = set()
        for section in (system, user):
            template = string.Template(section)
            if not template.is_valid():
                raise PromptError(
                    f"prompt {name!r} has an invalid placeholder (write $$ for a literal $)"
                )
            placeholders.update(template.get_identifiers())
        version = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return cls(name, system, user, version, frozenset(placeholders))

    @classmethod
    def load(cls, path: Path) -> "PromptTemplate":
        return cls.parse(path.stem, path.read_text(encoding="utf-8"))

    @classmethod
    def packaged(cls, relative_path: str) -> "PromptTemplate":
        """Load a template shipped inside the ``evalharness`` package."""
        resource = resources.files("evalharness").joinpath(relative_path)
        return cls.parse(Path(relative_path).stem, resource.read_text(encoding="utf-8"))

    def render(self, **values: str) -> tuple[str, str]:
        if missing := sorted(self.placeholders - values.keys()):
            raise PromptError(f"prompt {self.name!r}: missing value(s) for {missing}")
        if unexpected := sorted(values.keys() - self.placeholders):
            raise PromptError(f"prompt {self.name!r}: unexpected value(s) for {unexpected}")
        return (
            string.Template(self.system).substitute(values),
            string.Template(self.user).substitute(values),
        )


def load_prompt_dir(directory: Path, tasks: Iterable[str]) -> dict[str, PromptTemplate]:
    """Load ``<task>.md`` from ``directory`` for each task."""
    templates: dict[str, PromptTemplate] = {}
    for task in sorted(set(tasks)):
        path = directory / f"{task}.md"
        if not path.is_file():
            raise PromptError(f"no prompt for task {task!r}: expected {path}")
        templates[task] = PromptTemplate.load(path)
    return templates


def prompt_set_version(templates: Mapping[str, PromptTemplate]) -> str:
    """One version for a set of per-task prompts: changes if any of them changes."""
    lines = "".join(f"{task}:{templates[task].version}\n" for task in sorted(templates))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()[:12]


def json_block(value: Any, tags: Iterable[str]) -> str:
    """Pretty JSON for a delimited prompt block, with closing ``tags`` neutralised."""
    text = json.dumps(value, indent=2, ensure_ascii=False)
    for tag in tags:
        text = escape_for_tag(tag, text)
    return text


def read_json_block(text: str, tag: str) -> Any:
    """Parse the JSON inside ``<tag>...</tag>`` (as written by :func:`json_block`), or None."""
    match = re.search(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.DOTALL)
    try:
        return json.loads(match.group(1)) if match else None
    except json.JSONDecodeError:
        return None


def criteria_block(criteria: Sequence[str], tags: Iterable[str]) -> str:
    """Numbered ``<criterion id="n">`` lines; ids are 1-based."""
    lines = []
    for i, criterion in enumerate(criteria, start=1):
        for tag in tags:
            criterion = escape_for_tag(tag, criterion)
        lines.append(f'<criterion id="{i}">{criterion}</criterion>')
    return "\n".join(lines) or "(none provided)"
