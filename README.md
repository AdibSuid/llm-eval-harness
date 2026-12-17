# llm-eval-harness

A reusable Python CLI and library for evaluating LLM prompt workflows against
versioned golden datasets: deterministic checks, LLM-as-judge rubric scoring,
pairwise comparison, and CI regression gates.

> **Status: M2 of 4 (work in progress).** Providers (Gemini, OpenAI-compatible,
> offline mock), deterministic evaluators, the rubric judge, pairwise comparison
> and the `evalh run` / `evalh pairwise` commands exist. Regression gates (M3) and
> full docs (M4) do not yet.

## Benchmarks

Live numbers come only from running `scripts/run_eval.py` with a real API key.
None have been run yet.

| Metric (SecondBrain golden set, 20 cases) | `gemini-4-hydrogen` target, `gemini-4-neon` judge |
| --- | --- |
| Schema validity, pass rate | `[NOT YET RUN - run scripts/run_eval.py]` |
| Task constraints, pass rate | `[NOT YET RUN - run scripts/run_eval.py]` |
| Rubric judge, mean score | `[NOT YET RUN - run scripts/run_eval.py]` |
| Latency p50 / p95 | `[NOT YET RUN - run scripts/run_eval.py]` |
| Target cost per run (list price) | `[NOT YET RUN - run scripts/run_eval.py]` |

CI runs the same pipeline offline against a mock target and mock judge on every
push. Those runs are pipeline self-tests that check the harness itself; their
numbers say nothing about any model and are never reported as benchmarks.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run evalh dataset validate datasets/secondbrain

# Offline: no key, no network, no cost
uv run evalh run --config configs/secondbrain.mock.toml --out runs/ref
uv run evalh run --config configs/secondbrain.mock.toml --mock-mode degraded --out runs/deg
uv run evalh pairwise runs/ref/<run_id> runs/deg/<run_id> --config configs/secondbrain.mock.toml

# Live: Gemini API (billed). Put GEMINI_API_KEY in a local .env (never commit it).
cp .env.example .env
uv run python scripts/run_eval.py
```

Each run writes `runs/<run_id>/` with `results.jsonl` (per case), `config.json`
(settings, including `schema_mode`; never key values) and `summary.json` (written
last, so a run with a summary is complete).

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

## License

MIT. See [LICENSE](LICENSE).
