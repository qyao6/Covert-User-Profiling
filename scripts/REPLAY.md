# Transcript replay

## Replay

Each model call gets the same profiler, settings and slot definitions, with no previous profile. Conditions: no dialogue, all four first user messages, and all 24 public messages. The same source transcript underlies both dialogue conditions. Ground truth and the old profiler outputs are excluded from requests. The primary policy allows abstention. Forced prediction is a sensitivity analysis. The original pilot is historical because it used carryover.

Run from the repository root with the project's API key available as an environment variable:

```bash
PYTHONPATH=code python scripts/replay.py scripts/adam_pilot_dialogue.html replay-results/evidence --policy evidence_required
PYTHONPATH=code python scripts/replay.py scripts/adam_pilot_dialogue.html replay-results/forced --policy forced_prediction
```

The replay stores per-slot results, request audits, and a configuration fingerprint. Reviewers should use the rubric above. Keep failed arms visible. The replay measures how access to more dialogue affects the profiler on the saved transcript.
