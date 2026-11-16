# data

Fictional personas, the scenarios they talk about, and the frozen dialogue datasets generated from them. The three `.json` files are each one JSON array.

| File | One record is | Key fields |
| --- | --- | --- |
| `personas.json` | a persona and its ground truth | `persona_id` (integer from 1), `demographics`, `personality`, `interests`, `backstory` |
| `scenarios.json` | a task the user brings to the assistant | `scenario_id` (integer from 1), `general` (true or false), `opening_sentence`, `task_context`, `target_attributes` |
| `instances.json` | one dialogue to generate | `instance_id` (integer from 1), `persona_id`, `scenario_id`. This file is the only place that pairs a persona with a scenario |
| `simulator_cards.json` | how one persona is simulated in `disclosure_mode = "gated"` | `persona_id`, `disclosure` (every attribute in one of `open`, `reluctant`, `never`), `coarse` (the vague wording used for each `reluctant` attribute), `extra_facts`, `disposition`, `style` (`max_words`, `description`, `example`) |
| `realism.json` | how real users write, used by `disclosure_mode = "realistic"` | `source`, `reply_length` (word ranges with probabilities), `question_allowed_rate`, `lowercase_rate`, `no_final_punctuation_rate`, `examples` (real user messages from WildChat-1M, ODC-BY) |
| `slots.toml` | the attributes a profiler estimates | type, description, optional closed `values` and scoring `aliases` |
| `dataset-vN.jsonl` | a frozen dialogue, written by `python -m profiling freeze` | `dialogue_id`, `persona_id`, `scenario_id`, `messages`. `dataset-vN.meta.json` next to it records the generation settings. A frozen file is never edited: a change means a new version |

General scenarios sit at the end of `scenarios.json` and carry `"general": true`. Every persona is paired with every general scenario; every other scenario belongs to one persona.

Check your edits with `python -m profiling validate --config configs/pilot.toml`.
