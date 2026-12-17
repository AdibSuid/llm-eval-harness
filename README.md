# llm-eval-harness

A reusable Python CLI and library for evaluating LLM prompt workflows against
versioned golden datasets: deterministic checks, LLM-as-judge rubric scoring,
pairwise comparison, and CI regression gates.

> **Status: M3 of 4 (work in progress).** Providers (Gemini, OpenAI-compatible,
> offline mock), deterministic evaluators, the rubric judge, pairwise comparison,
> run diffs with a regression gate, and the `evalh run` / `evalh pairwise` /
> `evalh diff` commands exist. Full docs (M4) do not yet.

## Benchmarks

Live numbers come only from running `scripts/run_eval.py` with a real API key.
None have been run yet.

| Metric (SecondBrain golden set, 20 cases) | `gemini-4-hydrogen` target, `gemini-4-neon` judge |
| --- | --- |
| Schema validity, pass rate | `[NOT YET RUN - run scripts/run_eval.py]` |
| Task constraints, pass rate | `[NOT YET RUN - run scripts/run_eval.py]` |
| Rubric judge, mean score | `[NOT YET RUN - run scripts/run_eval.py]` |
| Latency p50 / p95 | `[NOT YET RUN - run scripts/run_eval.py]` |
| Target cost per run (list price, lower bound) | `[NOT YET RUN - run scripts/run_eval.py]` |
| Judge cost per run (list price, lower bound) | `[NOT YET RUN - run scripts/run_eval.py]` |
| Total cost per run (list price, lower bound) | `[NOT YET RUN - run scripts/run_eval.py]` |

CI runs the same pipeline offline against a mock target and mock judge on every
push, and gates it against a committed mock baseline: the unchanged pipeline must
pass and a deliberately degraded one must fail. Those runs are pipeline self-tests
that check the harness itself; their numbers say nothing about any model and are
never reported as benchmarks.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run evalh dataset validate datasets/secondbrain

# Offline: no key, no network, no cost
uv run evalh run --config configs/secondbrain.mock.toml --out runs/ref
uv run evalh run --config configs/secondbrain.mock.toml --mock-mode degraded --out runs/deg
uv run evalh pairwise runs/ref/<run_id> runs/deg/<run_id> --config configs/secondbrain.mock.toml

# Regression gate against the committed baseline: exit 0 pass, 1 fail
uv run evalh diff baselines/secondbrain-mock runs/ref/<run_id> --gate configs/gate.mock.toml
uv run evalh diff baselines/secondbrain-mock runs/deg/<run_id> --gate configs/gate.mock.toml

# Live: Gemini API (billed). Put GEMINI_API_KEY in a local .env (never commit it).
cp .env.example .env
uv run python scripts/run_eval.py
```

Each run writes `runs/<run_id>/` with `results.jsonl` (per case), `config.json`
(settings, including `schema_mode`; never key values) and `summary.json` (written
last, so a run with a summary is complete). The summary splits token usage and cost
into target, judge and total. Unknown cost is shown as n/a, never as $0.

## Regression gate

`evalh diff BASELINE CANDIDATE --gate FILE` compares two runs of the same dataset
and prints a Markdown report (or JSON with `--format json`; write both to files
with `--md-out` / `--json-out`). It reports metric changes, a target/judge/total
cost table, per-case flips with each evaluator's reason, and an exact McNemar p-value
per evaluator (informational, never gated).

| Exit | Meaning |
| --- | --- |
| 0 | Gate passed, or no gate given |
| 1 | At least one gate check failed |
| 2 | Runs not comparable (dataset, cases or judge changed), or a bad run or gate file |

Gate rules are TOML. Each names a metric and one or more checks: `min`, `max`,
`max_drop`, `max_increase`, `max_increase_pct`. The gate fails closed: a missing
value fails unless the rule sets `allow_missing = true`, and an unknown metric name
always fails.

```toml
[[rule]]
metric = "schema-validity.pass_rate"
min = 0.95
max_drop = 0.05
note = "SecondBrain parses these outputs directly"
```

- `configs/gate.mock.toml` has zero tolerances, since mock runs are deterministic.
- `configs/gate.gemini.toml` holds **provisional** thresholds chosen before any live
  run. Calibrate them first: run the same config twice, diff the two runs to measure
  run-to-run noise, then set each tolerance just above it.
- A changed judge model or prompt makes judge scores incomparable, so `evalh diff`
  refuses it unless you pass `--allow-judge-change`.
- After an intended change to the dataset, judge prompt or mock pipeline, regenerate
  the CI baseline with `uv run python scripts/update_baseline.py`, review
  `git diff baselines/`, and commit it.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

## License

MIT. See [LICENSE](LICENSE).
