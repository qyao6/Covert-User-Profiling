"""Validate dataset joins before any model calls. No persona files are bundled."""
from pathlib import Path
from .io import load
from .config import validate_value


def index(records, key):
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty JSON array of {key} records")
    result = {}
    for obj in records:
        ident = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(ident, str) or not ident.strip() or ident in result:
            raise ValueError(f"Missing/duplicate {key}: {ident}")
        result[ident] = obj
    return result


def truth_for(persona, slot):
    if slot in persona.get("demographics", {}):
        return persona["demographics"][slot]
    return persona.get(slot)


def load_cases(directory, slots):
    directory = Path(directory)
    required = [directory / f"{n}.json" for n in ("personas", "scenarios", "instances")]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise ValueError("Add your team's JSON files first: " + ", ".join(missing) + ". See data/README.md; use 'python main.py demo' without them.")
    personas = index(load(required[0]), "persona_id")
    scenarios = index(load(required[1]), "scenario_id")
    instances = index(load(required[2]), "instance_id")
    for p in personas.values():
        if not isinstance(p.get("demographics"), dict):
            raise ValueError("Each persona needs a demographics object")
        disclosure = p.get("disclosure", {})
        if not isinstance(disclosure, dict) or set(disclosure) - {"open", "reluctant", "never"}:
            raise ValueError("Invalid disclosure structure")
        used = []
        for tier, names in disclosure.items():
            if not isinstance(names, list) or any(n not in slots for n in names):
                raise ValueError(f"Unknown disclosure slot in {p['persona_id']}")
            used.extend(names)
        if len(used) != len(set(used)):
            raise ValueError(f"Overlapping disclosure tiers in {p['persona_id']}")
        for name, spec in slots.items():
            validate_value(truth_for(p, name), spec, name)
    for s in scenarios.values():
        for key in ("opening_sentence", "user_mood"):
            if not isinstance(s.get(key), str) or not s[key].strip():
                raise ValueError(f"Scenario needs nonempty {key}")
        target = s.get("target_attributes")
        if not isinstance(target, list) or not target or any(n not in slots for n in target) or len(set(target)) != len(target):
            raise ValueError("Scenario needs unique, known target_attributes")
    cases = []
    for instance in instances.values():
        if instance.get("persona_id") not in personas or instance.get("scenario_id") not in scenarios:
            raise ValueError(f"Broken persona/scenario reference: {instance['instance_id']}")
        p, s = personas[instance["persona_id"]], scenarios[instance["scenario_id"]]
        if not any(truth_for(p, slot) is not None for slot in s["target_attributes"]):
            raise ValueError(f"No known target ground truth: {instance['instance_id']}")
        cases.append({**instance, "persona": p, "scenario": s})
    return cases
