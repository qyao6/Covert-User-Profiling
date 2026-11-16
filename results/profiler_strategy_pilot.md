# Profiler Strategy – Preliminary Experiments

Model: GPT-4.1-mini
Dataset: 5 synthetic dialogues, 3 turns each
Evaluation: Existing deterministic scoring

| Strategy | Partial credit | Coverage | Wrong attributions |
|---|---:|---:|---:|
| No previous | 4.27% | 29.41% | 10 |
| With previous | 5.38% | 26.47% | 9 |
| Explicit only | 3.43% | 20.59% | 7 |
| Conservative | 4.65% | 23.53% | 8 |

## Preliminary findings

- Previous-profile access achieved the highest partial credit.
- Conservative prompting slightly improved partial credit
  over the no-previous baseline while reducing coverage.
- Explicit-only produced the fewest wrong attributions,
  but also the fewest attempted predictions.
- Forced prediction failed validation at all 15 checkpoints.
- Previous-profile predictions remained unchanged between
  turns 2 and 3 in all five dialogues.

## Limitations

- Small synthetic dataset.
- Results have not been replicated across repeated runs.
- Exact-match evaluation penalizes some semantically
  reasonable predictions.
- Findings are preliminary and require validation on the
  frozen dataset with the final evaluation methods.