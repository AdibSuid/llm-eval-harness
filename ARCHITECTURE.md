# Architecture

This document explains how `llm-eval-harness` is built, which alternatives were
rejected and why, what it costs to run, how it fails, where the judge can be wrong,
and which decisions still need a person. The [README](README.md) covers usage.

## 1. Purpose and scope

SecondBrain AI runs three LLM prompt workflows: extracting a checklist from a PDF,
drafting an email reply and scheduling a daily plan. Prompt edits and model changes
can quietly make them worse. The harness answers one question before such a change
ships: **is the candidate at least as good as the baseline on a fixed, versioned set
of cases, and what does it cost?** It returns that answer as an exit code that CI can
act on.

Non-goals: a hosted platform or UI, a general-purpose framework for any task, dataset
authoring tools, and model training.

## 2. System design

```mermaid
sequenceDiagram
    participant R as Runner
    participant T as Target model
    participant E as Deterministic evaluators
    participant J as Rubric judge
    participant M as Judge model
    R->>T: rendered prompt and output JSON schema
    T-->>R: raw output and token usage
    R->>E: schema validity, task constraints, latency, cost
    alt output passes schema validation
        R->>J: input, reference, candidate, criteria
        J->>M: JSON-encoded blocks, criteria
        M-->>J: reasoning and pass or fail per criterion
        J-->>R: fraction of criteria passed, usage, cost
    else output fails schema validation
        R->>R: judge score 0, no judge call
    end
    R->>R: append the case result to results.jsonl
```

| Part | Where | Responsibility |
| --- | --- | --- |
| Dataset | `datasets/secondbrain`, `src/evalharness/dataset.py` | JSONL cases (input, reference output, criteria), validated strictly and identified by a content hash |
| Tasks | `src/evalharness/tasks/secondbrain.py` | Per-task Pydantic output models and semantic checks (for example: a plan keeps every fixed event, stays inside working hours and meets due times) |
| Prompts | `prompts/secondbrain/v1`, `src/evalharness/prompts.py` | `string.Template` files, versioned by content hash |
| Providers | `src/evalharness/providers/` | Gemini, any OpenAI-compatible endpoint, and an offline mock; every failure is mapped to a typed, retryable-or-not error |
| Retries | `src/evalharness/providers/retry.py` | Exponential backoff with full jitter, `Retry-After`, a per-attempt timeout |
| Runner | `src/evalharness/runner.py` | Concurrency limit, per-case deadline, evaluation, summary |
| Evaluators | `src/evalharness/evaluators/` | Schema validity, task constraints, latency SLO, cost budget, rubric judge |
| Pairwise | `src/evalharness/pairwise.py` | Judges two runs case by case, in both orders |
| Diff and gate | `src/evalharness/diff.py`, `src/evalharness/gate.py` | Compares two runs and applies threshold rules |
| Reports | `src/evalharness/report.py`, `src/evalharness/benchmarks.py` | Markdown and JSON reports, and the README benchmark table |
| CLI | `src/evalharness/cli.py` | `evalh run`, `evalh pairwise`, `evalh diff`, `evalh dataset validate`, `evalh dataset stats` |

**Artifacts.** Each run writes `results.jsonl` (one record per case), `config.json`
(every setting, never key values) and `summary.json`. The summary is written last, so
a run without one is incomplete and is refused by every reader. The summary carries a
`schema_version`; version 2 splits cost into target, judge and total.

**Exit codes.** 0 success, 1 a validation or gate failure, 2 a usage error or runs that
cannot be compared. Keeping "the candidate is worse" (1) apart from "this comparison
means nothing" (2) stops a stale baseline from being reported as a model regression.

## 3. Decisions and rejected alternatives

| Decision | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Build or adopt | A small purpose-built harness | Adopting an open-source eval framework (promptfoo, DeepEval, OpenAI Evals, Inspect and others) | In a team, adopting one is usually right. Here the point was to own the semantics that matter: cost accounting that never guesses, comparability refusals, fail-closed gates. |
| Provider access | Plain `httpx` calls | Vendor SDKs or LangChain | Exact control of timeouts, retries and error mapping, few dependencies, and offline tests with `httpx.MockTransport` |
| Run storage | Plain files per run | A database | Diffable, easy to attach to CI, readable without the tool |
| Malformed output | Parse strictly; strip at most one code fence and record that it happened | Repairing JSON | Repair hides exactly the regressions the product would suffer |
| Judge scale | Pass or fail per criterion, reasoning first; score = fraction passed | A 1 to 10 scale | Binary verdicts are easier to check against human labels and drift less between judge models |
| Invalid output | Judge score 0, no judge call | Judging it anyway | No tokens spent grading output the product would reject |
| Pairwise order | Ask in both orders; disagreement is a tie | One order | Cancels position bias and measures it as a consistency rate |
| Gating | Thresholds on rates, means and per-case flips | Gating on p-values | 20 cases give little statistical power; see section 6 |
| Cost | Price only provider-reported usage; unknown is null | Estimating tokens with a local tokenizer | A guessed cost looks like a real one; a missing one is visible |
| Comparability | Refuse a changed dataset, case set or judge (exit 2) | Diffing anyway with a warning | Judge scores from a different judge are a different measurement |
| CI baseline | A committed mock run (`baselines/secondbrain-mock`) | Regenerating it in CI | A regenerated baseline would always match; a committed one catches drift |
| Model IDs | Pinned versions | `-latest` aliases | An alias update between two runs would change the model silently |
| Containers | One image (`Dockerfile`), built and gate-tested in CI | docker-compose | The CLI runs no services; the image runs as a non-root user with bases pinned by digest |

## 4. Latency and cost

**Calls per run.** A run with N cases makes N target calls and up to N judge calls
(none for schema-invalid outputs), plus retries. `evalh pairwise` adds two judge calls
per case where both runs produced valid, different outputs. When only one output is
valid, validity decides the case; identical outputs are a tie. Neither needs a call.

**Cost.** For each call, cost = (input tokens × input price + output tokens × output
price) / 1,000,000, using list prices from `src/evalharness/pricing.toml`. Each price
cites its source page and the date it was read. Gemini bills thinking tokens as output.
Totals are a lower bound, because failed attempts report no usage. Mock runs estimate
tokens with a heuristic, and estimates are never priced.

**Where the money goes.** The judge reads the task input, the reference, the candidate
and the criteria, so its prompts are longer than the target's. In every live config
the judge is also the more expensive model per token. Judge cost can therefore match
or exceed target cost, which is why reports show target, judge and total separately.
Measured for the Groq config (run 1, `benchmarks/secondbrain-groq/`): one 20-case
run cost $0.0104 for the target and $0.0151 for the judge, $0.0254 in total, at list
prices.

**Latency budget.** Each attempt has its own timeout (`attempt_timeout_s`). Each case
has a deadline (`case_timeout_s`) covering every attempt and backoff, after which it is
recorded as a timeout instead of stalling the run. Wall-clock time falls as
`concurrency` rises, until the provider rate-limits. The Groq config runs one case
at a time for that reason. When a rate limit asks for a wait longer than
`max_delay_s`, as a quota limit can, the harness gives up on that call at once rather
than wait out the deadline.

## 5. Failure modes

| Failure | What the harness does | Where it shows |
| --- | --- | --- |
| Rate limit (429) | Retries with backoff, honouring `Retry-After`; gives up if the wait exceeds `max_delay_s` | Case `error`, counted in error rate |
| Server error, 408, connection error, timeout | Retries with backoff | Case `error` or `timeout` |
| Auth, billing or bad request (other 4xx) | No retry | Case `error` with the provider's message, key redacted |
| Refusal or content filter | No retry | Case `error` |
| Response envelope not understood | No retry | Case `error` |
| Output not JSON or fails the schema | Scored 0 by schema validity; judge skipped | `schema-validity` pass rate |
| Judge call fails or returns a malformed verdict | Recorded as a judge error, never as a failed case | "judge errors" in summaries |
| Case deadline exceeded | Case stops | Case `timeout` |
| Run interrupted | No `summary.json` is written | Every reader refuses the run |
| Dataset, case set or judge changed | `evalh diff` refuses (exit 2) | stderr; `tests/test_baseline.py` catches baseline drift locally |
| Cost unknown | Stays null; a gate rule on it fails unless `allow_missing` | Reports show n/a |
| Misspelled metric in a gate rule | Always fails | Gate report lists available metrics |
| Hand-edited benchmark number | README check fails | `tests/test_benchmarks.py` |
| Docs drift from the code | Doc tests fail | `tests/test_docs.py` |
| Prompt injection in case content | Untrusted text is JSON-encoded inside tags, with `</` escaped | Judge prompt |
| Network use in tests | Blocked by an autouse fixture | `tests/conftest.py` |

## 6. Judge bias, calibration and nondeterminism

**Known judge biases and what addresses them.**

- **Position bias** (preferring the first or second answer): pairwise judging asks
  in both orders and reports how often the two orders agree.
- **Self-preference** (a model rating its own family's output higher): every live
  config uses the same vendor for target and judge. This is not mitigated yet. A
  cross-vendor judge and a human agreement check are the fixes.
- **Verbosity and style:** criteria are concrete requirements judged pass or fail,
  with reasoning written before the verdict.
- **Reference anchoring:** the judge sees a reference output and may penalise valid
  alternatives. Criteria are phrased as requirements, not "matches the reference".
- **Shared blind spots:** the 20 golden cases were written by an LLM and have not been
  reviewed by a person, so they may miss failures that an LLM judge also misses.

**Calibration.** Two kinds are needed; only the second has been started:

1. *Judge against humans.* Hand-label pass or fail for a sample of criteria, measure
   agreement with the judge, and repeat whenever the judge model or prompt changes.
   Not measured; no script exists yet.
2. *Gate thresholds against noise.* Run one config twice without changes, diff the
   runs, and set each tolerance just above the differences seen. Done once for the
   Groq config (`benchmarks/secondbrain-groq/` against
   `benchmarks/secondbrain-groq-aa/`): task-constraints pass rate -7.7 pp, judge mean
   score +0.025, 2 judge verdicts flipped to fail and 2 to pass, total cost +1.2%.
   `configs/gate.groq.toml` sets its tolerances just above these, and a test checks
   that it passes this pair. One pair is a single sample of the noise; more pairs
   would tighten it. The thresholds in `configs/gate.gemini.toml` are still
   provisional policy: its limit of one judge regression fails this identical pair.

**Nondeterminism.** The same prompt can produce different output on every call:
sampling, provider-side batching and model updates all contribute. Gemini 4 models
ignore temperature. The Groq judge runs at temperature 0, which reduces variance
but does not guarantee identical output. The harness makes the rest reproducible:
pinned model IDs, hashed prompts and dataset, and every setting in `config.json`.

**Small samples.** With 20 cases, pass rates are coarse. Wilson 95% intervals, computed
by the harness's own `wilson_interval`:

- 20 of 20 passing: 83.9% to 100.0%
- 19 of 20 passing: 76.4% to 99.1%

Exact McNemar p-values for per-case pass/fail flips, from `mcnemar_exact`:

- 5 regressions and 0 improvements: p = 0.0625
- 4 regressions and 1 improvement: p = 0.3750

Five cases flipping from pass to fail with none improving is a real regression for a
product, yet it does not reach p < 0.05. That is why the gate uses calibrated
thresholds on flips and rates, and reports p-values for context only. The mock
pipeline is deterministic, so its CI gate (`configs/gate.mock.toml`) tolerates no
change at all.

## 7. What still needs a person

- Reviewing the golden cases and their criteria; they are LLM-authored and unreviewed.
- Measuring judge-human agreement, and repeating it when the judge changes.
- Setting gate thresholds from A/A runs, and revisiting them when models change.
- Deciding whether a judge change is acceptable (`--allow-judge-change`).
- Reading per-case regressions before overriding a failed gate.
- Reviewing `git diff baselines/` before committing a regenerated baseline
  (`scripts/update_baseline.py`).
- Approving live runs, which cost money, and recording them
  (`scripts/update_benchmarks.py`).

## 8. Security and privacy

API keys come from the environment or a local `.env` file (gitignored; see
`.env.example`). They are sent only in request headers, redacted from error messages,
and never written to run artifacts. The base URL of each provider is part of the
config, so every run records where its requests went. Dataset content is treated as
untrusted when it is placed in judge prompts.

## 9. Limitations

- 20 synthetic cases across 3 tasks: enough to catch large regressions, not to rank
  close models.
- No live results recorded yet; the README marks them `[NOT YET RUN - run scripts/run_eval.py]`.
- Same-vendor judging, and no judge-human agreement data.
- Costs are list-price lower bounds; discounts, batch pricing and surcharges are not
  modelled.
