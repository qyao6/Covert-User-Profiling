# src

The `profiling` package. Each track works in its own subpackage; changes to `core/` affect everyone and go in their own pull request.

| Subpackage | Track | Notes |
| --- | --- | --- |
| `core/` | shared | Model client with a disk cache, file I/O, config and data loading |
| `generate/` | 1 | `simulate.py` writes the draft dataset, `freeze.py` the frozen one, `disclosure.py` is the lexical screen used by `disclosure_mode = "strict"` |
| `review/` | 2 | `judge.py`: an LLM judge reviews each draft dialogue against its persona. It sees ground truth, so it stays separate from the profiler |
| `profile/` | 4, 5 | `infer.py`. Must not import `core/data.py`: the profiler never sees ground truth |
| `evaluate/` | 3 | `score.py` is rule-based scoring. The judge model and the human-agreement check are not written yet |
