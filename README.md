# Persona profiling experiment

A simulated user and helper chat through three personal scenarios per fictional persona. A separate profiler updates its estimates after each scenario. Python compares the estimates against the persona's reference profile and writes an HTML report.

## Run on GitHub

1. Unzip the snapshot and push its contents to the root of your own repository. Include the hidden .github directory. This snapshot contains no Git history or repository secrets.
2. In Settings → Secrets and variables → Actions, create a repository secret named OPENAI_API_KEY using your own key.
3. Open Actions → All personas report → Run workflow.
4. Open the completed run and download all-personas-report. Unzip and open visual_report.html. Use all-personas-raw-results to inspect transcripts, predictions, and validation failures.

## Files

- personas/ holds the fictional profiles. scenarios/ defines tasks. instances/ pairs personas with tasks. The batch excludes general scenarios.
- prompts/user_simulator.txt controls the fictional user's replies.
- code/safety_pipeline/experiment.py contains the separate helper and profiler prompts and runs the conversation.
- slots.toml defines the fields to predict. api_alice_progression_settings.json provides shared API settings. The batch runner overrides persona selection and discovers every persona.
- scripts/run_all_personas.py runs the batch and assembles the report.

For local input validation, use Python 3.11+ and run from the snapshot root:

```sh
python -m pip install 'jsonschema>=4,<5'
PYTHONPATH=code python scripts/run_all_personas.py batch-results --validate-only
```

For a live local run, provide OPENAI_API_KEY in your shell environment and omit --validate-only.

For a smaller run, edit RUN_EXPERIMENT.json and launch **Run selected experiment**. To compare the profiler's outputs with no dialogue, only openings, and full dialogue, launch **Transcript replay**. The replay uses a bundled fictional transcript. See scripts/REPLAY.md for its local commands.
