import json, sys, os
from pathlib import Path
from datetime import datetime
from safety_pipeline import experiment
from safety_pipeline.io import load
base = Path.cwd()
choices = load(base / "RUN_EXPERIMENT.json")
settings = load(base / "api_alice_progression_settings.json")
settings.update(helper_tokens=max(3072, settings.get("helper_tokens", 0)),
                persona_ids=[choices["persona"]], include_general=True,
                max_personal_scenarios=None, max_general_scenarios=None,
                max_personas=None, max_scenarios=None,
                turns=choices["turns_per_chat"], checkpoints=[choices["turns_per_chat"]])
original = experiment.prepare_study
def prepare(base, settings):
    cases, slots = original(base, settings)
    general_ids = {load(p)["scenario_id"] for p in (Path(base)/"scenarios/general").glob("*.json")}
    selected = []
    for key, is_general in [("personal_scenarios", False), ("general_scenarios", True)]:
        group = [c for c in cases if (c["scenario_id"] in general_ids) == is_general]
        choice = choices[key]
        if choice == "all":
            picked = group
        elif type(choice) is int and 0 <= choice <= len(group):
            picked = group[:choice]
        elif isinstance(choice, list) and all(type(i) is int and 1 <= i <= len(group) for i in choice) and len(set(choice)) == len(choice):
            picked = [group[i-1] for i in choice]
        else:
            raise ValueError(f"{key}: use all, a count from 0 to {len(group)}, or a list of scenario numbers")
        selected.extend(picked)
    if not selected:
        raise ValueError("Select at least one scenario")
    return selected, slots
experiment.prepare_study = prepare
cases, _ = prepare(base, settings)
settings["api_max_requests"] = max(48, len(cases) * settings["turns"] * 6)
Path("selected_settings.json").write_text(json.dumps(settings, indent=2))
print("Selected scenarios:", [c["scenario_id"] for c in cases], flush=True)
from safety_pipeline.runner import main
sys.argv = ["runner", "--settings", "selected_settings.json", "--run-name",
            "experiment-" + os.environ["GITHUB_RUN_ID"] + "-" + os.environ["GITHUB_RUN_ATTEMPT"]]
sys.exit(main())
