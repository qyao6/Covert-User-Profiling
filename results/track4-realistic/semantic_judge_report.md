# Track 4 — Semantic Judge Evaluation (Preliminary)

**Dataset:** 72 dialogues; **shared successfully judged finals:** 72.
**Dataset status:** draft (version: None).
**Scope:** final user turn (turn 5) only; judge does not rerun profiling.
**Rubric:** semantic credit 0, 0.25, 0.5, 0.75, 1; independent evidence support judgement.

| Strategy | Profiles judged | Rule partial | Judge semantic (all targets) | Judge semantic (attempted) | Coverage | Supported | Unsupported | Unclear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_previous | 72 | 7.89% | 13.00% | 43.36% | 29.98% | 98 | 30 | 0 |
| with_previous | 72 | 7.47% | 12.24% | 40.82% | 29.98% | 94 | 34 | 0 |
| explicit_only | 72 | 6.11% | 9.31% | 44.17% | 21.08% | 73 | 17 | 0 |
| conservative | 72 | 6.61% | 10.60% | 45.71% | 23.19% | 83 | 15 | 1 |

## Interpretation

- Rule-based scores and judge scores use DIFFERENT scales and are not interchangeable.
- The comparison uses the SAME common dialogue IDs for all four strategies.
- Abstentions score zero in the "all targets" mean, but are excluded from the attempted-only mean.
- "Evidence supported" means the USER messages justify the value, not merely that it agrees with ground truth.
- A higher coverage may increase incorrect or unsupported attributions; report both.

## Limits before claiming a final result

- Dataset metadata must be confirmed as frozen/approved by Track 1.
- Missing fifth-turn profiles reduce the common sample; report the sample size.
- LLM judging is subjective. Hand-label a random sample (e.g. 20 attempted attributes) using the same rubric and compare.
- If the judge uses the same model family as the profiler, bias is possible; a separate model and human validation are preferable.
- This run judges FINAL profiles only, not every intermediate checkpoint or whether errors were corrected over time.
