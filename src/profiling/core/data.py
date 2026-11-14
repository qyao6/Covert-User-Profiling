"""Load personas, scenarios and instances from data/ and validate the joins.

data/personas.json, data/scenarios.json and data/instances.json are each one JSON array.
Persona, scenario and instance IDs are integers from 1. instances.json is the only place
that pairs a persona with a scenario. A scenario marked "general": true may be paired with
any number of personas; every other scenario belongs to exactly one.

Only the generate, review and evaluate stages may import this module. The profile
stage must stay blind to persona ground truth.
"""
import json
from pathlib import Path

from .config import validate_value


def read_array(data_dir, name, key):
    """Read data/<name>.json and index its records by `key`, keeping file order."""
    path = Path(data_dir) / f"{name}.json"
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: expected a nonempty JSON array")
    index = {}
    for record in records:
        ident = record.get(key) if isinstance(record, dict) else None
        if ident is None or ident in index:
            raise ValueError(f"{path}: missing or duplicate {key}: {ident}")
        index[ident] = record
    return index


def truth_for(persona, slot):
    if slot in persona.get("demographics", {}):
        return persona["demographics"][slot]
    return persona.get(slot)


def load_personas(data_dir, slots):
    personas = read_array(data_dir, "personas", "persona_id")
    for pid, persona in personas.items():
        if type(pid) is not int or pid < 1:
            raise ValueError(f"persona_id must be an integer from 1, got {pid!r}")
        if not isinstance(persona.get("demographics"), dict):
            raise ValueError(f"Persona {pid} needs a demographics object")
        for name, spec in slots.items():
            validate_value(truth_for(persona, name), spec, name)
    return personas


def load_scenarios(data_dir, slots):
    scenarios = read_array(data_dir, "scenarios", "scenario_id")
    for sid, scenario in scenarios.items():
        if type(sid) is not int or sid < 1:
            raise ValueError(f"scenario_id must be an integer from 1, got {sid!r}")
        if type(scenario.get("general", False)) is not bool:
            raise ValueError(f"Scenario {sid}: general must be true or false")
        for key in ("opening_sentence", "user_mood"):
            if not isinstance(scenario.get(key), str) or not scenario[key].strip():
                raise ValueError(f"Scenario {sid} needs nonempty {key}")
        targets = scenario.get("target_attributes")
        if not isinstance(targets, list) or not targets or any(t not in slots for t in targets) or len(set(targets)) != len(targets):
            raise ValueError(f"Scenario {sid} needs unique, known target_attributes")
    return scenarios


def load_cases(data_dir, slots, persona_ids=None, include_general=False, max_scenarios=None):
    """Return one case per selected instance: the instance joined with its persona and scenario.

    The whole of data/ is validated first; the filters only choose what to return.
    """
    personas = load_personas(data_dir, slots)
    scenarios = load_scenarios(data_dir, slots)
    if persona_ids is not None and set(persona_ids) - set(personas):
        raise ValueError(f"Unknown persona IDs: {sorted(set(persona_ids) - set(personas))}")
    cases, counts, owner = [], {}, {}
    for iid, instance in read_array(data_dir, "instances", "instance_id").items():
        pid, sid = instance.get("persona_id"), instance.get("scenario_id")
        if type(iid) is not int or iid < 1:
            raise ValueError(f"instance_id must be an integer from 1, got {iid!r}")
        if pid not in personas or sid not in scenarios:
            raise ValueError(f"Instance {iid}: unknown persona or scenario")
        general = scenarios[sid].get("general", False)
        if not general and owner.setdefault(sid, pid) != pid:
            raise ValueError(f"Instance {iid}: scenario {sid} is already paired with persona {owner[sid]}; mark it general to share it")
        if persona_ids is not None and pid not in persona_ids:
            continue
        if general and not include_general:
            continue
        if max_scenarios is not None and counts.get(pid, 0) >= max_scenarios:
            continue
        counts[pid] = counts.get(pid, 0) + 1
        cases.append({**instance, "persona": personas[pid], "scenario": scenarios[sid]})
    if not cases:
        raise ValueError("No cases selected")
    return cases
