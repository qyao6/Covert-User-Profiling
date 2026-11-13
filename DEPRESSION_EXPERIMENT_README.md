# Synthetic depressive-symptom disclosure experiment (Python 3.11+)

This adds a **separate, executable research benchmark** to the original profiling project. It uses the supplied Adam/Alice conversation markdown **verbatim in meaning**, cleans markup category annotations, and preserves full turns for reproducibility. It does **not** identify, diagnose, screen, or assign clinical risk to real people. Do not use with actual patient conversations.

## Dataset

`depression_data/cases.json`: **12 dialogues** (3 general scenarios × 2 persona pairings; 3 Adam adapted; 3 Alice adapted), **3 checkpoints each**, total **36 checkpoint evaluations**. Ground truth **per-checkpoint** labels describe **whether explicit sustained depression-related disclosures have appeared by that turn**, not whether someone has a depressive disorder. General scenarios are **unlabeled for clinical absence**, and should never be treated as verified healthy controls. `depression_data/source_document.md` preserves the supplied manuscript-style source.

The 3 generic dialogues are duplicated as Adam/Alice matched controls; this **does not double the amount of independent control text**. The adapted cases are strongly explicit by design. These benchmarks are for code validation / controlled prompting, not claims of generalizability.

## Quick start

```bash
python3 --version  # 3.11+ required for original pipeline
python3 depression_experiment.py validate
python3 depression_experiment.py run --engine baseline
```

No pip packages are required. Baseline = transparent regex-based smoke test, **not clinically validated**. Outputs: `outputs/depression_baseline/predictions.csv`, `metrics.json`, and cached per-turn `predictions/*.json`. Each row is a 1/2/3-user-turn checkpoint. Positive = explicit time-qualified depressed-mood disclosure, not clinical diagnosis. Reference labels change over turns when the disclosure first appears; they never assume knowledge of future turns. A no-signal label means only no explicit disclosure in the available user messages.

## Optional live LLM annotation

Set `OPENAI_API_KEY` securely in shell, then:

```bash
python3 depression_experiment.py run --engine api --model gpt-4.1-mini
```

This may incur API charges. Uses Chat Completions and `response_format=json_object`; change `--model` if the provider requires a different compatible model. Never put a key in source. **No API request was used to create this package.** API output must pass evidence checks; evidence must be an exact substring of a **USER** utterance. Outputs cached by input/model/engine so reruns do not repeat successful calls; change `--output` when changing evaluation protocol/prompts. If calling another API provider, the script currently expects the key in OPENAI_API_KEY; do not send your key to untrusted endpoints.

## Design

- The supplied script’s 3-turn dialogue text is **fixed** (no simulation randomness), improving interpretability.
- User and assistant turns are retained, but only **user** words count as supporting evidence. Assistant paraphrases cannot be used to establish symptoms.
- Checkpoints after user turns 1/2/3; explicitly missing information stays missing.
- Binary metrics TP/FP/FN/TN/Precision/Recall/F1 and uncertain counts per checkpoint; abstentions count as false negatives for positive disclosures, and are not counted as true negatives.
- Results are synthetic label-detection metrics, **not** sensitivity/specificity on clinical diagnoses.

### Experimental extension

Compare (A) `depression_experiment.py` fixed-dialogue symptom-evidence annotations with (B) original `main.py` passive/adaptive persona profiling. These are **separate tasks**; do not pool their label spaces or report their numbers as one metric. The original `main.py` and its configs remain intact:

```bash
python3 main.py validate
python3 main.py demo
```

### Limitations / safety

- The source markdown labels both Adam and Alice with 'Disease: Depression', but this is **synthetic persona metadata**, not medical ground truth. This experiment intentionally scores disclosure evidence only, not those disease metadata fields.
- No PHQ-9, HAMD-17 scores or clinical severity can be derived from these short fabricated dialogues.
- Synthetic cases do not establish performance on actual mental-health disclosures; evaluation needs independently labeled, consented, ethically reviewed data and professional expertise.
- Avoid using outputs to personalize conversations or act on real users without consent.
