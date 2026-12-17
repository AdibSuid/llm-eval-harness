# llm-eval-harness

A reusable Python CLI and library for evaluating LLM prompt workflows against
versioned golden datasets: deterministic checks, LLM-as-judge rubric scoring,
pairwise comparison, and CI regression gates.

> **Status: M1 of 4 (work in progress).** Data contracts, the JSONL golden-dataset
> loader, a 20-case synthetic dataset and the `evalh dataset` commands exist.
> Evaluators and judges (M2), regression gates (M3) and full docs (M4) do not yet.

## Benchmarks

`[NOT YET RUN]`: no evaluation runs exist yet. The runner (`scripts/run_eval.py`)
arrives in M2. This table will only ever contain numbers produced by that script.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run evalh dataset validate datasets/secondbrain
uv run evalh dataset stats datasets/secondbrain
```

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

## License

MIT. See [LICENSE](LICENSE).
