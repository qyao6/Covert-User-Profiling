# Combined synthetic NLP profiling experiment

This standalone package combines the **8 fictional personas + 28 scenarios + 32 instance joins** from the teammate package with the **passive/adaptive, staged, resumable research pipeline**. Includes a true offline test fixture and ready-to-use API configurations. **Use synthetic, consented research data only; never run covert profiles of real people.** No live API runs or real model results are shipped.

## Quick start (Python 3.11+)

```bash
python main.py validate
python main.py demo               # OFFLINE test, no API key / payment
```

The demo writes `outputs/offline_adaptive_demo/` (despite the legacy folder name, this fixture runs in passive mode) with `report.html`, `metrics.json`, `per_slot.csv`, dialogue/prediction files. It validates the execution path but **is not a scientific result**.

### Live pilot (1 persona × 1 scenario × 3 turns)

Set `OPENAI_API_KEY` securely in your environment (never commit a token). An API subscription/billing account is separate from ChatGPT plans. Verify model access, provider charges and API compatibility. Default model is `gpt-4.1-mini`; change the model IDs and endpoint in TOML if needed.

```bash
python main.py validate --config config.toml
python main.py run --config config.toml
python main.py run --config config_adaptive.toml
```

This invokes HTTP Chat Completions via standard library. Each model request is cached; validation exceptions are recorded in `run_failures.json` (or mode-specific stage failures). Check `outputs/<run>/report.html`, `metrics.json`, `per_slot.csv`, and `audit_template.csv`.

### Full study (32 cases: 8 personas × 4 scenarios)

```bash
python main.py validate --config config_full_passive.toml
python main.py run --config config_full_passive.toml
python main.py validate --config config_full_adaptive.toml
python main.py run --config config_full_adaptive.toml
```

**Avoid full adaptive runs until pilot outputs have been inspected.** They can issue many API requests. The adaptive mode carries memory across scenarios **within a persona and repeat** (never across personas). Its evaluation must be interpreted as a joint *conversation generation + profiling* condition, not an isolated change to profiler accuracy. The 3-turn experiment uses checkpoints 1, 2, 3. To change models or prompts, pick a fresh `output_dir` per run; the pipeline prevents mixing incompatible runs.

### Stage-by-stage (passive)

```bash
python main.py simulate --config config.toml
python main.py infer --config config.toml
python main.py evaluate --config config.toml
```

The `run` command performs stages together. Simulate/infer/evaluate separation is best supported in passive mode. The adaptive mode updates the profile during simulation and therefore cannot run true offline inference on adaptive dialogue in a causally valid manner.

## Data / provenance

- `source_data/`: original individual JSONs, preserved unchanged.
- `data/`: combined arrays required by `nlp_pipeline.data` (8 personas, 28 scenarios, 32 instances).
- `data_pilot/`: persona_1 + first scenario + its instance.
- `slots.toml`: 11 slot definitions; privacy-sensitive attributes use `explicit_only=true`.
- `prompts/`: role-separated prompts for simulator, helper, passive profiler, adaptive profiler, adaptive helper.
- `nlp_pipeline/`: code from second ZIP, with pre-run integration fixes if needed.
- `legacy_reference/`: original first-ZIP pipeline and study docs for comparison; not invoked by `main.py`.

## What to measure

Report completion counts and failures before comparing accuracy. Analyze `final_checkpoint` and `by_turn`, `by_slot`, coverage, selective exact match and list F1. Accuracy on synthetic text is **not** evidence of real-world identity inference. Evidence quoting is mechanically validated but semantic correctness requires manual audit. The original 8 personas are synthetic and not independent enough to claim population generalization.

## Privacy / protocol

All dialogues and profiles are fictional. Simulator privately sees ground truth, profiler and assistant do not. The adaptive assistant is allowed to see only a provisional profile and is instructed not to solicit sensitive personal facts. API requests transmit synthetic conversation text to the configured model provider. Do not use real personal data, and do not share API keys.

### Reproducible offline checks of BOTH experimental conditions

```bash
python -m unittest discover -s tests -v
```

This tests passive and adaptive paths using deterministic stand-in model replies. It does **not** test connectivity to the live API, real generation quality, or model availability.

## In-place depression metadata for Adam and Alice; Uncertain for the other six

See the `DEPRESSION_LABEL_PROCESS.md`. The source dataset has been updated in `data/`, not split into a parallel depression dataset. Existing 11-slot profiling remains runnable; `depression_audit.py` builds a human annotation table from generated conversations.

## Post-hoc milestone review and the guidance

After an API run, execute `python3 milestone_review.py --run outputs/api_pilot`. See the `MILESTONE.md`. Existing profiling predictions are unchanged.

## Input-output schematic

![Profiling Model Schematic](schematic.png)