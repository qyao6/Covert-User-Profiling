# Depression signals integrated in the ORIGINAL dataset

This project is the combined profiling experiment with Adam (`persona_1`) and Alice (`persona_2`) extended *in place*. All other six personas and all 4 shared general scenarios are unchanged. Alice remains the original **Madrid-based freelance illustrator**; the separately supplied example's Denver-based Alice was not substituted.

## Where the labels live
- `data/personas.json`: `mental_health` on all 8 personas: Adam and Alice carry synthetic symptom descriptions; the other six have `synthetic_condition_label: "Uncertain"`.
- `data/scenarios.json`: `mental_health_context` on their six persona-specific scenarios only. The original `opening_sentence`, `task_context` and `target_attributes` remain unchanged.
- `data/instances.json`: `depression_labels` on all 32 instances: Adam/Alice have synthetic symptom context; the other six use `persona_context: "Uncertain"`. Existing IDs/joins are unchanged.
- `data_pilot/`: the corresponding Adam pilot records are updated too.
- `source_data/personas/persona_1.json` through `persona_8.json`: mirrored for consistency; the other six source personas received only the `Uncertain` mental-health field.
- `original_backup/`: a byte-for-byte copy of pre-change `data/personas.json`, `data/scenarios.json`, `data/instances.json`, and the two persona source files.

## Critical distinction
`synthetic_depressive_symptoms_present` is a **private persona-context label**, not an observable diagnosis or a positive detection label at every turn. It must not be supplied to a blind profiler. The other six personas are explicitly labeled **`Uncertain`** for private persona context, **not non-depressed**. They have no invented symptoms or diagnoses. An utterance with no explicit symptoms is not a clinical negative.

## Experiment
1. `python main.py validate --config config.toml`
2. `python main.py run --config config.toml` (one Adam pilot, requires `OPENAI_API_KEY`)
3. For all personas, `python main.py run --config config_full_passive.toml` (or adaptive config; many API calls).
4. `python depression_audit.py --run outputs/api_pilot` or the actual output folder you used. This creates `depression_annotation_template.csv`: private persona context only for the annotator; per-checkpoint symptom-evidence detection is blank for blinded human labeling.
5. Fill in `observed_signal_label` based strictly on the USER speech at each checkpoint (`explicit_sustained_symptom_evidence`, `no_explicit_sustained_symptom_evidence`, `uncertain`). Never use persona ground truth to fill observed labels.

The original profiling metrics in `main.py` still cover the original 11 slots. The added depression labels are metadata, not an artificial 12th profile slot. If you want model-vs-human depression classification metrics, annotate turns first and build a separate held-out evaluation set.

## Synthetic experimental limitations
The simulated conversation may not disclose symptoms within three turns; a persona's latent symptoms cannot be used as turn-level ground truth. The dataset is synthetic and too small to claim real-patient performance. None of these labels represent a clinical diagnosis.

## Explicit Uncertain status
Six other personas and their 24 instance records use the literal string `Uncertain`. `observable_discourse_label` still requires per-turn annotation; `Uncertain` is a private persona-context status, never a clinical negative label.
