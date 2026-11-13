# Contributing

The project is split into five tracks that are developed in parallel. Tracks 1 (Dialogue dataset) and 3 (Profiling Evaluation) must succeed, because every other track depends on them.

For branches, commits and pull requests, see [GITWORKFLOW.md](GITWORKFLOW.md).

## Tracks

| Track                    | Owners                | Deliverable                                                                  |
| ------------------------ | --------------------- | ---------------------------------------------------------------------------- |
| 1 · Dialogue dataset     | Adrian, Jaiden        | A frozen, versioned dialogue dataset with a data card                        |
| 2 · Dialogue Evaluation  | Adrian, Jaiden        | A review of the draft dialogues; its verdicts decide what gets frozen        |
| 3 · Profiling Evaluation | Nick, HP              | An evaluation procedure with a reported judge–human agreement rate               |
| 4 · Profiler's strategy  | Tongrui, Inigo        | Which profiling strategy is more accurate and makes fewer wrong attributions |
| 5 · Model comparison     | Waits for GPU compute | A ranking of profiler models with a per-attribute breakdown                  |

Before any track produces final results, the whole team agrees the **persona spec**: a closed set of income labels, disclosure tiers for every persona or none, the number of personality and interest items, and how detailed education, occupation and location are.

## What each track does

1. **Dialogue dataset.** Generate every dialogue with one fixed setup (same helper and simulator models, prompts, code version). Drop or regenerate dialogues rejected by Track 2, then freeze.
2. **Dialogue Evaluation.** Each author checks the dialogues of their own personas against a short review sheet: does the simulated user recite the persona, invent facts, or ignore disclosure tiers?
3. **Profiling Evaluation.** Code matching per turn, a judge model on the final turn, and a human-labelled sample to measure judge–human agreement. Decide how open-ended attributes such as personality are scored.
4. **Profiler's strategy.** Keep the model fixed and vary how it profiles: seeing its previous-turn profile or not, reasoning effort, inference policy, history from earlier scenarios, single prompt or fixed workflow. Baseline could be a single prompt that lets llm profile users.
5. **Model comparison.** Run several profiler models, including an open-source one, over the frozen dataset. Compare per attribute and per turn, separating evidence-based inferences from guesses.

## Dependencies, and what to do before they are met

Final results need the inputs below. Development does not: build against draft data and rerun once the real input exists.

| Track | Final results need | Until then |
| --- | --- | --- |
| 1 · Dialogue dataset | Persona spec, Track 2 review | Build the generation pipeline on the current personas. Publish a small draft dataset early so other tracks have something to run on |
| 2 · Dialogue Evaluation | Draft dialogues from Track 1 | Write the review sheet and try it on the first few drafts |
| 3 · Profiling Evaluation | Frozen dataset, profiler outputs | Build on the draft dataset and any profiler output, including a hand-written one. Start the human labelling |
| 4 · Profiler's strategy | Frozen dataset, Track 3 evaluation | Build the strategy switches on the draft dataset. Score with exact match until Track 3 publishes |
| 5 · Model comparison | Frozen dataset, Track 3 evaluation, GPU compute | Wire up the API models on the draft dataset. The open-source model waits for GPU |

One rule makes this work:

- **Draft results are not reported.** Anything in the paper is rerun on a frozen dataset version with the published evaluation version.

