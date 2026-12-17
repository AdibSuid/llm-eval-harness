import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

CaseFactory = Callable[..., dict[str, Any]]
JsonlWriter = Callable[..., Path]


@pytest.fixture
def make_case() -> CaseFactory:
    """Build a valid pdf_checklist_extraction case, with optional field overrides."""

    def _make(**overrides: Any) -> dict[str, Any]:
        case: dict[str, Any] = {
            "id": "case-001",
            "task": "pdf_checklist_extraction",
            "input": {"document_title": "SOP", "pages": ["1. Lock the door."]},
            "reference_output": {
                "title": "SOP",
                "items": [{"text": "Lock the door", "source_page": 1}],
            },
            "criteria": ["Extracts the single numbered action"],
            "tags": ["baseline"],
            "provenance": "synthetic",
        }
        case.update(overrides)
        return case

    return _make


@pytest.fixture
def write_jsonl(tmp_path: Path) -> JsonlWriter:
    """Write rows (dicts are JSON-encoded, strings are written verbatim) to a .jsonl file."""

    def _write(name: str, rows: Iterable[dict[str, Any] | str], *, newline: str = "\n") -> Path:
        lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((newline.join(lines) + newline).encode("utf-8"))
        return path

    return _write


_LOCAL_HOSTS = {None, "localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to reach the network: the suite must run offline, without keys."""
    import socket

    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(f"network access attempted in tests: {address!r}")
        real_connect(self, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in _LOCAL_HOSTS:
            raise RuntimeError(f"DNS lookup attempted in tests: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
