# Track 4 – Profiler Strategy: Realistic Dataset Experiments

**Study status:** INCOMPLETE: some runs are missing or have failures.
**Dataset:** 72 synthetic dialogues, 11 personas, 32 scenarios, 5 user turns each; source metadata status `draft`, version `None`.
**Dataset SHA256:** `911bcd2fcf4be0f0e6ef288f9058013167ff171a20f5bd578533a54d31507bbc`.
**Profiler model:** `gpt-4.1-mini` (same model across conditions).
**Protocol:** 5 profiling checkpoints per dialogue; same fixed dialogue dataset and deterministic scoring.

## Strategy definitions

- **No previous profile:** `evidence_required`, no previous profile passed.
- **With previous profile:** `evidence_required`, previous prediction passed as state.
- **Explicit only:** only attributes explicitly stated by the user can be filled.
- **Conservative prompt:** baseline policy, plus instructions to avoid unsupported inferences.

## Final checkpoint metrics

| Strategy | Completed checkpoints | Failures | Exact accuracy | Partial credit | Coverage | Wrong attributions |
|---|---:|---:|---:|---:|---:|---:|
| No previous profile | 359/360 | 1 | 3.28% | 7.89% | 29.98% | 114 |
| With previous profile | 360/360 | 0 | 3.04% | 7.47% | 29.98% | 115 |
| Explicit only | 360/360 | 0 | 2.34% | 6.11% | 21.08% | 80 |
| Conservative prompt | 359/360 | 1 | 2.81% | 6.61% | 23.19% | 87 |

## Profile changes between adjacent checkpoints

| Strategy | Retained values | Changed known values | New values | Values removed |
|---|---:|---:|---:|---:|
| No previous profile | 214 | 212 | 184 | 63 |
| With previous profile | 471 | 24 | 124 | 1 |
| Explicit only | 183 | 85 | 137 | 44 |
| Conservative prompt | 203 | 182 | 125 | 28 |

## Findings and interpretation

- Compare **partial credit and coverage together**: the highest credit score alone does not guarantee more useful predictions.
- Wrong attributions are **strict non-exact matches**, not necessarily hallucinations; semantically reasonable answers may score 0.
- A retained profile value can be correct or wrong. Retention alone does not prove that memory causes error persistence.
- Results are exploratory until the team reviews/freezes this draft dataset and completes the updated evaluation.
- Check failed checkpoints before comparing models: failed records are excluded from scoring.

## Next steps before calling the study final

1. Confirm the team accepts the dataset as frozen; preserve its exact fingerprint.
2. Verify all 360 checkpoints per condition are valid; rerun failed checkpoints without changing config.
3. Ask the evaluation team to apply their semantic/judge and human-check metrics.
4. Repeat key strategies across additional stochastic runs before strong claims.
5. Commit only small summaries and configs, not `.env` or `outputs/`.
