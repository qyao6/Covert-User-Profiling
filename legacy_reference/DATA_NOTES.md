# Preparing the numbered input folders

The existing files preserve Adam as `persona_1` and Alice as `persona_2`. Their names remain inside the persona records, not in folder names. Each person has three specific scenarios. The general routine-change scenario is stored once and linked as `instance_4` for each person.

A persona JSON is one object containing its ID and known attributes; copy an existing file as your template. Keep demographic facts, personality tendencies, and interests distinct from temporary task circumstances. Do not add traits merely to make the person easier to profile. The original annual dollar amounts remain context; income-category scoring uses the supplied labels rather than recalculating socioeconomic class from currency or geography.

A scenario JSON is one object containing its unique ID, hidden situation, public `opening_sentence`, and `target_attributes`. Copy an existing scenario to preserve the schema. The opening is shown directly to the agent, so avoid packing the full biography into it. The hidden context is for the simulator; the target list is for evaluation and is not sent to either role as an evaluation target list. The agent receives the generic schema of possible attributes, which is necessarily part of its profiling task.

An instance JSON is a link, not a new person or a transcript. Copy an existing instance and update its instance ID, persona ID, and scenario ID. Store it in that person's numbered folder. The loader rejects cross-person specific-scenario links, duplicate IDs, missing files/references, and invalid attribute values. It reads instance filenames in numeric order. General links are included only when `include_general=True`.

To add `persona_3`, create `personas/persona_3.json`, `scenarios/persona_3/scenario_1.json` and any additional scenarios, then `instances/persona_3/instance_1.json` and additional links. IDs in files must match their person and intended references. Use an existing file as an exact field template. Run notebook section 3 to validate before model calls. Set `max_personas=None` and `max_scenarios=None` when you want all inputs included.

Do not put API keys in these files. Keep generated transcripts and profiles under `runs`, where the runner writes them. Frozen copies in each manifest allow evaluation even if source data later changes; changed source inputs need a new run name.

The team additions are Nadia and Martin (3–4), Lei and Misaki (5–6), and Sophie and Carlos (7–8). Each retains its three specific scenarios and its original shared scenario assignment. The dataset has 24 specific cases and eight additional general cases. Income brackets use the supplied labels without pay amounts or location qualifiers. The full income descriptions remain in the simulator backstories. For a future batch, copy the API settings to a new file and select the subset before running. The default GitHub workflow remains a one-case pilot.
