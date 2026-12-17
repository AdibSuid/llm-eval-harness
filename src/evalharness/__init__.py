"""evalharness: evaluate LLM prompt workflows against golden datasets."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llm-eval-harness")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
