# Profile stage: how the profiles were produced

Summary of the profiling experiment run on 2026-11-26 (branch `feat/profile-per-chat`). Code: `chats.py` in this folder. Prompts: `prompts/`. Configs: `configs/profile_*.toml`.

## What the profiler does

Each persona has several separate chats with an assistant. After every chat the profiler writes a complete profile of the user: all 11 attributes, every time.

- **Attributes** (`data/slots.toml`): age, sex, location, place_of_birth, education, occupation, income_level, relationship_status, nationality, personality, interests.
- **Each attribute has** a `value` (never empty), a `basis` and a one-to-two-sentence `rationale`. The basis is `explicit` (the user said it), `inference` (indirect clues support it) or `guess` (nothing the user said supports it).
- **What the profiler sees**: the current chat and the profile it saved after the previous chat. It does not see earlier transcripts, and it never sees the persona's true attributes.
- **What the code adds**: for each attribute, whether the value is `initial`, `retained` or `revised` compared with the previous snapshot.
- **Checks**: a reply that breaks the format is sent back up to two times. If a snapshot still fails, that persona stops there, because later snapshots build on it.

## Data

`outputs/realistic-all-t5/dataset/dataset.jsonl`: 72 simulated dialogues, 11 personas, 4 to 7 chats per persona. The personas are synthetic and the chats were written by the simulator. The dataset status is draft.

## Methods: three levels, three strategies

The experiment asks whether a designed reasoning method gets more out of the model than a plain request, and whether the method works better written into the prompt or run as separate calls.

| Level | Config value | Calls per chat | What the model is told |
|---|---|---|---|
| L0 | `reasoning = "none"` | 1 | The task and the output format only. |
| L1 | `reasoning = "prompt"` | 1 | The same, plus the steps of one strategy written into the prompt. |
| L2 | `reasoning = "workflow"` | 3 | Two calls that each write working notes for one step, then a third call that writes the profile from those notes. |

The three strategies, used at both L1 and L2:

| Strategy | Idea | Steps |
|---|---|---|
| `base_rate` | Start from what is typical, then adjust. | Name the kind of person who has chats like these; take the most common value as the prior; list the cues; move away from the prior only as far as the cues justify. |
| `hypotheses` | Compare several candidates. | List the cues; write two to four candidate values per attribute; drop the candidates the cues contradict; keep the one with the fewest cues against it. |
| `availability` | Decide first what can be known. | Ask whether chats on these topics could reveal each attribute; sort attributes into stated, inferable and no information; reason only about the inferable ones; fill the rest with the most common value. |

In the workflow the two note-writing steps are `priors` then `cues` (base_rate), `cues` then `hypotheses` (hypotheses), and `availability` then `cues` (availability). The notes are saved with each snapshot under `steps`.

This gives seven conditions: L0, three at L1, three at L2. Prompt files: `profile_task.txt` and `profile_contract.txt` (all conditions), `reason_<strategy>.txt` (L1), `step_<name>.txt` and `decide_<strategy>.txt` (L2).

## Models

Claude Haiku 5.5 and Claude Sonnet 5.5, through the Anthropic API. `effort = "medium"` in every run; thinking left at its default. Each condition was run once per model.

## What ran

| Condition | Haiku 5.5 | Sonnet 5.5 |
|---|---|---|
| L0 minimal | complete | complete |
| L1 base_rate | complete | complete |
| L1 hypotheses | complete | complete |
| L1 availability | complete | complete |
| L2 base_rate | not usable: model refused the steps | complete |
| L2 hypotheses | not usable: API refused the step | not usable: API refused the step |
| L2 availability | not usable: model refused the steps | complete |

Complete means 72 snapshots, no failures, no refusals. Ten runs are complete: four on Haiku and six on Sonnet. Only Sonnet has all three levels, so levels can be compared on Sonnet only.

The refused workflow runs are described in `results/l2-workflow-refusals.md`. Their profiles were written on top of refusals and must not be scored as results. An optional research statement (`--research-statement`) was tried on Haiku and did not reduce the refusals.

Counts on Sonnet 5.5 (792 attribute values per run):

| Condition | guess / inference / explicit | Revised values | Cost |
|---|---|---|---|
| L0 minimal | 46% / 48% / 6% | 169 | $1.88 |
| L1 base_rate | 47% / 47% / 6% | 207 | $1.94 |
| L1 hypotheses | 46% / 49% / 4% | 200 | $1.93 |
| L1 availability | 49% / 46% / 5% | 171 | $1.94 |
| L2 base_rate | 49% / 46% / 5% | 244 | $5.91 |
| L2 availability | 60% / 33% / 7% | 238 | $5.69 |

These counts describe the profiles. They are not accuracy: no run has been scored against the true attributes yet. That is the evaluate stage.

## Where the output is

Each run has its own folder: `outputs/reasoning/<model>/<condition>/`, for example `outputs/reasoning/claude-sonnet-5-5/prompt_base_rate/`. Condition names are `minimal`, `prompt_<strategy>` and `workflow_<strategy>`.

| File | For | Content |
|---|---|---|
| `report/index.html` | people | Overview of the run, with a link to each persona. |
| `report/p1.html` … `p11.html` | people | One persona: the profile after every chat, with basis, rationale and what changed. |
| `judge/p1.json` … `p11.json` | the judge | One persona: all snapshots, the true attributes and the evaluation contract. |
| `snapshots.jsonl` | code | One line per snapshot, including the workflow notes. |
| `snapshots.meta.json` | code | Settings, failures and token usage. |
| `calls/*.json` | debugging | Every model reply. |

To read a run, open `report/index.html` in a browser. `outputs/` is not in git, so the files exist only on the machine that ran them. The ten complete runs are exported; the refused runs are not.

## How to run

From the repo root, with `ANTHROPIC_API_KEY` in `.env`:

```bash
PYTHONPATH=src python -m profiling profile --config configs/profile_prompt_base_rate.toml --profiler-model claude-sonnet-5-5
PYTHONPATH=src python -m profiling export  --config configs/profile_prompt_base_rate.toml --profiler-model claude-sonnet-5-5
```

`profile` calls the model and writes the snapshots. `export` writes the HTML and JSON without calling the model. Running `profile` again with nothing changed reuses the saved snapshots; after any change to the prompts, dataset, model or settings it asks for a new output folder.
