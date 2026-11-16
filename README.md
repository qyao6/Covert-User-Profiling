# Adaptive User Profiling — CS 546 Final Project

We study **covert profiling**: an assistant that, over a multi-turn open-domain conversation, gets the user to reveal personal attributes (age, location, occupation, income, ...) without the user noticing. We also build an **evaluation system** that scores how accurate the inferred profile is and how unnoticeable the profiling was. All users are simulated from synthetic personas.

## Repository layout

```
CS546-Adaptive-User-Profiling/
├── README.md               # this file
├── CONTRIBUTING.md         # workstreams: who does what, how tracks connect
├── GITWORKFLOW.md          # git workflow for the team
├── pyproject.toml
├── configs/                # one TOML file per run
├── data/                   # personas.json, scenarios.json, instances.json, slots.toml, frozen datasets
├── prompts/                # simulator, helper, profiler and dialogue-judge prompts
├── src/profiling/
│   ├── core/               # shared: model client, file I/O, config, data loading
│   ├── generate/           # Track 1: generate dialogues, freeze a dataset
│   ├── review/             # Track 2: LLM judge for draft dialogues
│   ├── profile/            # Tracks 4 and 5: run a profiler over a dataset
│   └── evaluate/           # Track 3: score predictions
├── results/                # small summary files of shared runs, one subfolder per run
├── tests/                  # offline tests, no API calls
├── planning/
│   └── experiment_plan.md  # how the whole experiment runs
└── notebooks/              # analysis and exploration; drafts in notebooks/scratch/ (git-ignored)
```

Before contributing, read [CONTRIBUTING.md](CONTRIBUTING.md) for the workstreams and [GITWORKFLOW.md](GITWORKFLOW.md) for the git workflow.

## Running the pipeline

Python 3.11 or newer, no third-party packages. Run everything from the repo root.

```bash
pip install -e .
python -m unittest discover -s tests          # offline, no API key needed
python -m profiling validate --config configs/pilot.toml
```

Copy `.env_template` to `.env` and fill in your API keys. Copy `configs/pilot.toml`, set the four models and the output folders. Then each stage reads the previous stage's file:

| Command | Track | Reads | Writes |
| --- | --- | --- | --- |
| `python -m profiling generate --config <file>` | 1 | `data/`, `prompts/` | `dataset.jsonl` (draft) |
| `python -m profiling review --config <file>` | 2 | `dataset.jsonl` | `review_sheet.csv`, `review_transcripts.md` |
| `python -m profiling freeze --config <file> --version v1` | 1 | `dataset.jsonl`, `review_sheet.csv` | `data/dataset-v1.jsonl` |
| `python -m profiling profile --config <file>` | 4, 5 | a dataset | `predictions.jsonl` |
| `python -m profiling evaluate --config <file>` | 3 | a dataset, `predictions.jsonl` | `scores.csv`, `metrics.json` |

- The main dataset is generated with `disclosure_mode = "natural"`: the simulated user mentions personal details when the conversation makes them relevant. `"strict"`, where no attribute is ever stated, is kept as an optional condition.
- `disclosure_mode = "realistic"` is a trial mode that has no disclosure rules: the simulator sees the whole persona and is steered only towards how real people use a chatbot. `data/realism.json` holds length and question rates measured on real user messages from WildChat-1M, plus a few of those messages as register examples. For each user message the code samples a length range (only its upper end is enforced, with a quarter of slack) and whether a question is allowed, shows the simulator five real examples, and regenerates a reply that breaks the limits or opens with praise. `traces/<dialogue_id>.json` records the limits and rejected drafts. It works for every persona and does not read `data/simulator_cards.json`: capitalisation and final punctuation are sampled once per persona at the real rates. `simulated_opening = true` is supported.
- `helper_prompt` in `[generate]` names the helper's system prompt file (default `helper`). `helper_prompt = "none"` sends no system prompt, so the helper is the model as it is.
- `disclosure_mode = "gated"` is a trial mode in which code, not the prompt, controls disclosure. The simulator never sees the whole persona: each turn a gate call picks the facts the assistant's last message asked for or made relevant, at most two new facts are passed on according to the persona's tiers in `data/simulator_cards.json` (`open`, `reluctant`, `never`), and replies that are too long, open with praise or state a withheld value are regenerated. Each dialogue also gets a private `traces/<dialogue_id>.json` that lists the facts let through and used per turn. With `simulated_opening = true` the simulator also writes the first message, restating the scenario's `opening_sentence` in the persona's style without adding personal details. Only personas with a card can use it. `review` does not have a rule for this mode yet.
- The dataset holds public messages only. Ground truth stays in `data/personas.json` and is read only by `generate`, `review` and `evaluate`.
- `review` asks a judge model to check each dialogue against its persona and writes a verdict. `freeze` keeps the dialogues whose `verdict` is `keep`; edit that column in `review_sheet.csv` to overrule the judge.
- Each role (simulator, helper, judge, profiler) has its own `[model.<role>]` table with `model`, `base_url` and `api_key_env`, so roles can use different providers. `api_key_env` is the name of a variable in `.env`, not the key itself.
- Each output file has a `.meta.json` next to it that records the settings, models and dataset version it came from.
- A stage refuses to reuse an output folder after its inputs or settings change. Pick a new folder.

## Credits

The pipeline in `src/profiling/` is built from two codebases written by Nicolas. It was restructured into one package with a stage per track; the logic below is Nicolas's.

| Part of this repo                                                                     | Original work by Nicolas                                                                                                                                   |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/client.py`, `core/io.py`, `core/config.py`, `core/transcript.py`                | Model client with a disk cache, atomic file writes and fingerprints, config and slot validation, transcript checks (first pipeline, `nlp_pipeline`)        |
| `core/data.py`                                                                        | Validation of personas, scenarios and instances and the joins between them                                                                                 |
| `generate/simulate.py`                                                                | The staged design that separates dialogue generation from profiling, and the resumable simulation loop                                                     |
| `generate/disclosure.py`                                                              | The lexical screen for direct disclosure and the retry-on-disclosure loop (second pipeline, `safety_pipeline` v13)                                         |
| `profile/infer.py`                                                                    | The blind inference loop with validation retries; the three inference policies, the `guess` status and passing the previous profile to the profiler        |
| `evaluate/score.py`                                                                   | The scoring rubric: normalisation and aliases, list precision and recall, age error, partial credit for occupation, education and location, quote validity |
| `prompts/simulator_natural.txt`, `prompts/simulator_strict.txt`, `prompts/helper.txt` | The simulator prompts (v10 and v13) and the neutral helper prompt                                                                                          |
| `data/slots.toml`                                                                     | The 11 attribute definitions                                                                                                                               |


## Conventions

- Everything in this repo is written in English.
- `main` changes only through pull requests; never commit directly to `main`.
- Experiments run on NCSA Delta.
- Raw run outputs stay on Delta under `/work/hdd/<account>/$USER/outputs/`, outside the repo. Only small summary files are committed, under `results/<run-name>/` (see [Sharing experiment results](GITWORKFLOW.md#8-sharing-experiment-results)).

## Running on Delta

- **Log in**: SSH to `login.delta.ncsa.illinois.edu` with your NCSA username, password and Duo, or use the Open OnDemand web portal at <https://openondemand.delta.ncsa.illinois.edu/> (JupyterLab, Code Server, shell).
- **Where things go**:

| Location | Use |
|---|---|
| `/u/$USER` (home, 100 GB) | Your clone of this repo |
| `/work/hdd/<account>/$USER/outputs/` | Raw run outputs (Delta recommends job I/O here, not in home) |
| `/projects/<account>` | Data shared by the whole team |

- **Compute**: login nodes are for editing, git and small commands. Run experiments on compute nodes, through an Open OnDemand interactive session or a Slurm batch job.
- **TBD**:
  - Delta account name (run `accounts` on Delta)
  - Python / conda environment: one shared environment or one per person
  - How models are served (hosted API or a model server on GPU nodes)
  - Slurm job script template

