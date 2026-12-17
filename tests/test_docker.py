"""Static checks on the container build: pinned bases, no secrets in the build context."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_every_base_image_is_pinned_by_digest() -> None:
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    bases = re.findall(r"^FROM\s+(\S+)", dockerfile, flags=re.MULTILINE)

    assert bases
    stage_names = set(re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", dockerfile, flags=re.MULTILINE))
    for base in bases:
        assert base in stage_names or re.search(r"@sha256:[0-9a-f]{64}$", base), base


def test_image_runs_as_a_non_root_user() -> None:
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")

    users = re.findall(r"^USER\s+(\S+)", dockerfile, flags=re.MULTILINE)
    assert users
    assert users[-1] not in {"root", "0"}


def test_build_context_excludes_secrets_and_local_runs() -> None:
    ignored = set((REPO / ".dockerignore").read_text(encoding="utf-8").split())

    assert {".env", ".env.*", "runs/", ".venv/", ".git/"} <= ignored
    assert "!.env.example" in ignored
