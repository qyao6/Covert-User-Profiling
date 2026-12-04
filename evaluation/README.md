# Profile evaluation

This evaluator compares the saved profiler predictions with the answer key for each fictional persona after each chat. The default mode reproduces the reported LLM-assisted rubric scores. An LLM helped define the semantic mappings. The frozen Python evaluator applied them to the exports.

## Reproduce the reported scores

From this folder, with Python 3.11 or later:

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

The command writes to a new `results/` folder. To rerun, pass a new path with `--output results_second_run`. You can also replace the inputs using `--archive path/to/reasoning.zip --ground-truth path/to/ground_truth.json`.

## Included inputs

- `inputs/reasoning.zip` is the original export archive. The runner reads JSON from the `judge/` folders only. It does not rerun or read the chats for grading.
- `inputs/ground_truth.json` contains the grading references for the 11 fictional personas, extracted from those exports and checked for consistency across the 10 runs.
- `inputs/EXPORT_README.md` and `inputs/l2-workflow-refusals.md` document the supplied archive and run exclusions.
- `RUBRIC.md` explains the scoring policy. `rubric.py` contains the original Python scoring code. Its implementation determines the reproduced scores.

The packaged inputs produce 720 snapshots and 7,920 attribute rows, of which 7,700 have ground truth and receive scores. Exact and partial-credit accuracy are reported separately. For list attributes, Python calculates one-to-one weighted F1. Extra predictions and missed references both increase the denominator without adding matching credit.

## Outputs

- `EVALUATION_SCORES.html` is the interactive report. Open it in a browser and choose a run, a persona, and either every chat or the final profile. It works offline.

- `attribute_verdicts.csv` has the prediction, reference, scores, and grading reason for every attribute, plus profiler rationale when available.
- `summary.csv` aggregates results by model and condition, with attribute, chat-stage, and final-profile breakdowns.
- `checkpoint_*.csv` contains the evaluated rows for each completed run.
- `coverage.json` records counts, hashes of both inputs, the rubric version, and which evaluator ran.

## Optional API judge for future runs

Set `OPENAI_API_KEY` in your shell or your CI secrets. `.env.example` documents the variable. Choose a model available to your API account that supports Structured Outputs.

```bash
python evaluate.py --api-model YOUR_MODEL_ID --output results_api
```

This opts in to billable requests. The API judge receives the attribute, prediction, reference, and rubric. For list attributes it grades individual item pairs, and Python calculates weighted F1. Python also handles normalized exact matches and age tolerance. The output records the requested and returned model IDs. The scores reported in the project used the frozen Python rubric mode.
