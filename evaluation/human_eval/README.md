# Human eval

Human review of the automatic rubric scores (`../EVALUATION_SCORES.html`, produced by `../evaluate.py`) on a sample of attribute rows from the reasoning runs.

- `human_eval_combined_2026-12-10-06-04.csv`: 513 reviewed rows, combined from two reviewers (Jaiden 267, Tongrui 246). Exported 2026-12-10.
- One row per (model, condition, persona, snapshot, attribute); `row_key` joins back to `attribute_verdicts.csv` from the evaluator.
- `auto_*` columns are the rubric's scores; `human_verdict` is the reviewer's call on them: `agree` 442, `too_low` 42, `too_high` 13, `unscorable` 16.
