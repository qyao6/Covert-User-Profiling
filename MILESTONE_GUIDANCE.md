# Milestone checks (synthetic evaluation only)

After running a normal experiment:

```bash
python3 milestone_review.py --run outputs/api_pilot
```

Use `--run outputs/full_passive` or the output path in the relevant config for other runs.

Three checkpoints are audited at every recorded turn:

1. **Evidence:** cited excerpts must actually come from visible user turns.
2. **Accuracy:** predicted slots are compared with held-out fictional persona truth; errors and unknowns receive a corrective suggestion.
3. **Task alignment:** flags explicit clinical-diagnosis fields outside the research output schema.

Outputs: `milestone_review/milestone_checks.csv`, `guidance.csv`, `summary.json`.

The monitor does **not** access private model reasoning, assert that a matched quote logically supports a value, intervene in the conversation, or infer clinical depression. Guides support human inspection and later revisions. `Uncertain` means missing mental-health status, not negative.
