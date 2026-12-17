# SecondBrain golden dataset (synthetic)

Golden cases for three SecondBrain AI workflows: PDF checklist extraction,
email reply drafting and daily plan scheduling.

## Provenance: 100% synthetic

- All cases were **written by an LLM (Claude, Anthropic) on 2026-12-17** under the
  direction of the repository author. They are not production data.
- Every case carries `"provenance": "synthetic"`, and `tests/test_golden_dataset.py`
  fails if any case does not.
- **They have not yet been reviewed by a human domain expert.** They have been checked
  automatically: every input and reference output validates against its task contract,
  and every reference daily plan is checked against its own input (deadlines, working
  hours, fixed events, time-zone conversion, minutes scheduled per task).
- All people, companies, buildings, email addresses and phone numbers are fictional.
  Email domains use the reserved `.example` TLD (RFC 2606). Any resemblance to real
  entities is coincidental.

## Files

| File | Task | Cases |
|---|---|---|
| `pdf_checklist.jsonl` | `pdf_checklist_extraction` | 7 |
| `email_reply.jsonl` | `email_reply_draft` | 7 |
| `daily_plan.jsonl` | `daily_plan_schedule` | 6 |

The loader treats the directory as one dataset. Its identity is a SHA-256 hash of the
*content*, so reformatting a line, reordering keys or moving a case between files does not
change it, but changing any value does.

## Case format

One JSON object per line:

| Field | Meaning |
|---|---|
| `id` | Unique slug, prefixed by task (`pdf-checklist-`, `email-reply-`, `daily-plan-`). |
| `task` | Registered task name. Selects the input and output contracts. |
| `description` | What the case is testing, in one sentence. |
| `input` | Task input. Validated against the task's input model. |
| `reference_output` | One acceptable answer. Validated against the task's output model. |
| `criteria` | Case-specific rubric lines for the LLM judge (M2). |
| `tags` | Coverage labels. `edge-case` marks deliberately hard or adversarial cases. |
| `provenance` | `synthetic`, `human_authored` or `production_redacted`. |

Task contracts are in `src/evalharness/tasks/secondbrain.py`.

## Coverage notes

- **Checklist:** clean SOP, OCR noise, no actionable items (hallucination check),
  embedded prompt injection, Bahasa Malaysia circular, mixed date formats, actions
  interleaved with reference tables across three pages.
- **Email:** meeting acceptance, angry customer with constrained concessions, Manglish,
  credential phishing (must set `needs_human_review`), multi-question thread, ambiguous
  request needing clarification, formal Bahasa Malaysia.
- **Daily plan:** normal day, over-capacity (a task must be left unscheduled and
  explained), clashing events, empty task list, time-zone conversion (Europe/London
  to Asia/Kuala_Lumpur), deadlines overriding priority.

## Limitations

- **A reference output is one good answer, not the only one.** Email wording and plan
  ordering can legitimately differ. Use references as exemplars for judge and pairwise
  scoring, not as exact-match targets.
- **20 cases is enough for smoke testing and regression gating**, not for statistically
  confident comparisons between models.
- **LLM-written gold can share the biases of an LLM judge** (for example, a preference for
  its own phrasing). Human review of these cases is an open item.

## Adding a case

Append a line to the relevant file, then run:

```bash
uv run evalh dataset validate datasets/secondbrain
uv run pytest tests/test_golden_dataset.py
```
