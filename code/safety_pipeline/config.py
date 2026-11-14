import math
import tomllib
from pathlib import Path


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def read_config(path):
    path = Path(path).resolve()
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    e, m = cfg["experiment"], cfg["model"]
    for key in ("data_dir", "output_dir", "slots_file", "prompts_dir"):
        e[key] = str((path.parent / e[key]).resolve())
    e.setdefault("mode", "adaptive")
    e.setdefault("carry_across_scenarios", True)
    if e["mode"] not in ("adaptive", "passive") or type(e["carry_across_scenarios"]) is not bool:
        raise ValueError("mode must be adaptive/passive; carry_across_scenarios must be boolean")
    positive_int(e["turns"], "turns")
    positive_int(e["repeats"], "repeats")
    if not isinstance(e["checkpoints"], list) or not e["checkpoints"]:
        raise ValueError("checkpoints must be a nonempty list")
    for t in e["checkpoints"]:
        positive_int(t, "checkpoint")
        if t > e["turns"]:
            raise ValueError("checkpoint exceeds turns; change config explicitly")
    e["checkpoints"] = sorted(set(e["checkpoints"]) | {e["turns"]})
    for obj, key in ((m, "retries"), (cfg["inference"], "validation_retries")):
        if type(obj[key]) is not int or obj[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if not isinstance(m["timeout_seconds"], (int, float)) or not math.isfinite(m["timeout_seconds"]) or m["timeout_seconds"] <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    for role in ("simulator", "assistant", "profiler"):
        if not isinstance(m[role], str) or not m[role].strip():
            raise ValueError(f"Missing model for {role}")
        opts = m.get(role + "_options", {})
        if set(opts) & {"model", "messages", "response_format", "stream", "n"}:
            raise ValueError("Model options cannot override routing, format, streaming or n")
    return cfg


def read_slots(path):
    with open(path, "rb") as f:
        slots = tomllib.load(f)["slots"]
    if not slots:
        raise ValueError("At least one slot is required")
    for name, spec in slots.items():
        if spec.get("type") not in {"integer", "string", "list"}:
            raise ValueError(f"Invalid type for {name}")
        if not spec.get("description"):
            raise ValueError(f"Missing description for {name}")
        if "explicit_only" in spec and type(spec["explicit_only"]) is not bool:
            raise ValueError("explicit_only must be boolean")
        if "values" in spec:
            vals = spec["values"]
            if not isinstance(vals, list) or not vals:
                raise ValueError("values must be nonempty")
            for val in vals:
                validate_value(val if spec["type"] != "list" else [val], spec, name, check_values=False)
        if not isinstance(spec.get("aliases", {}), dict) or any(not isinstance(k, str) or not isinstance(v, str) for k,v in spec.get("aliases", {}).items()):
            raise ValueError("aliases must map strings to strings")
    return slots


def validate_value(value, spec, name, check_values=True):
    if value is None:
        return
    kind = spec["type"]
    valid = ((kind == "integer" and type(value) is int) or
             (kind == "string" and isinstance(value, str) and bool(value.strip())) or
             (kind == "list" and isinstance(value, list) and bool(value) and
              all(isinstance(v, str) and v.strip() for v in value) and
              len(set(value)) == len(value)))
    if not valid:
        raise ValueError(f"{name}: expected nonempty {kind} or null")
    if check_values and "values" in spec:
        vals = value if kind == "list" else [value]
        if any(v not in spec["values"] for v in vals):
            raise ValueError(f"{name}: value outside closed label set")


def prompts(cfg):
    root = Path(cfg["experiment"]["prompts_dir"])
    return {role: (root / f"{role}.txt").read_text(encoding="utf-8")
            for role in ("simulator", "assistant", "profiler", "adaptive_profiler", "adaptive_assistant")}
