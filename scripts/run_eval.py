"""Run an evaluation; defaults to the live Gemini config.

    uv run python scripts/run_eval.py                                  # live, needs GEMINI_API_KEY
    uv run python scripts/run_eval.py --config configs/secondbrain.mock.toml   # offline

API keys are read from a local .env file (never committed) or the environment.
All other flags are passed to `evalh run`.
"""

import sys
from pathlib import Path

from evalharness.cli import app

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "secondbrain.gemini.toml"


def main(argv: list[str]) -> None:
    args = argv if "--config" in argv else ["--config", str(DEFAULT_CONFIG), *argv]
    app(["run", *args], prog_name="run_eval.py")


if __name__ == "__main__":
    main(sys.argv[1:])
