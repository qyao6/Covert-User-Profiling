"""Read and validate the run config and the slot definitions."""
import math
import os
import tomllib
from pathlib import Path

DISCLOSURE_MODES = ("natural", "strict", "gated", "realistic")
POLICIES = ("evidence_required", "explicit_only", "forced_prediction")
ROLES = ("simulator", "helper", "profiler", "judge")
ROLE_KEYS = ("model", "base_url", "api_key_env", "json_mode", "options")


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def resolve_role(m, role):
    """Settings for one role, from its [model.<role>] table.

    Each role names its own `model`, `base_url` and `api_key_env`, so roles can use
    different providers. `json_mode` falls back to [model]; `options` is optional.
    """
    spec = m.get(role)
    if not isinstance(spec, dict) or set(spec) - set(ROLE_KEYS):
        raise ValueError(f"[model.{role}] must be a table with keys from {ROLE_KEYS}")
    for key in ("model", "base_url", "api_key_env"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"[model.{role}] needs {key}")
    options = spec.get("options", {})
    if set(options) & {"model", "messages", "response_format", "stream", "n"}:
        raise ValueError("Model options cannot override routing, format, streaming or n")
    return {"model": spec["model"], "base_url": spec["base_url"], "api_key_env": spec["api_key_env"],
            "json_mode": spec.get("json_mode", m.get("json_mode", True)), "options": options}


def load_env(path=".env"):
    """Read KEY=VALUE lines from a .env file into the environment. Existing variables win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if value:
            os.environ.setdefault(key.strip().removeprefix("export ").strip(), value)


def read_config(path):
    """Paths in the config are relative to the directory the command runs from."""
    with Path(path).open("rb") as f:
        cfg = tomllib.load(f)
    d, m = cfg["data"], cfg["model"]
    d.setdefault("personas", None)
    d.setdefault("include_general", False)
    d.setdefault("max_scenarios", None)
    if d["max_scenarios"] is not None:
        positive_int(d["max_scenarios"], "max_scenarios")
    if type(m["retries"]) is not int or m["retries"] < 0:
        raise ValueError("retries must be a nonnegative integer")
    if not isinstance(m["timeout_seconds"], (int, float)) or not math.isfinite(m["timeout_seconds"]) or m["timeout_seconds"] <= 0:
        raise ValueError("timeout_seconds must be positive")
    for role in ROLES:
        m[role] = resolve_role(m, role)
    if "generate" in cfg:
        g = cfg["generate"]
        positive_int(g["turns"], "turns")
        positive_int(g["repeats"], "repeats")
        if g["disclosure_mode"] not in DISCLOSURE_MODES:
            raise ValueError(f"disclosure_mode must be one of {DISCLOSURE_MODES}")
        if not isinstance(g.get("helper_prompt", "helper"), str) or not g.get("helper_prompt", "helper").strip():
            raise ValueError("helper_prompt must be the name of a file in prompts/ without .txt, or \"none\" for no system prompt")
        if type(g.get("simulated_opening", False)) is not bool or (g.get("simulated_opening") and g["disclosure_mode"] not in ("gated", "realistic")):
            raise ValueError("simulated_opening must be true or false, and true only with disclosure_mode gated or realistic")
    if "profile" in cfg:
        p = cfg["profile"]
        if not isinstance(p["checkpoints"], list) or not p["checkpoints"]:
            raise ValueError("checkpoints must be a nonempty list")
        for turn in p["checkpoints"]:
            positive_int(turn, "checkpoint")
        p["checkpoints"] = sorted(set(p["checkpoints"]))
        if p["inference_policy"] not in POLICIES:
            raise ValueError(f"inference_policy must be one of {POLICIES}")
        if type(p["see_previous_profile"]) is not bool:
            raise ValueError("see_previous_profile must be boolean")
        if type(p["validation_retries"]) is not int or p["validation_retries"] < 0:
            raise ValueError("validation_retries must be a nonnegative integer")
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
        if "values" in spec:
            values = spec["values"]
            if not isinstance(values, list) or not values:
                raise ValueError("values must be nonempty")
            for value in values:
                validate_value(value if spec["type"] != "list" else [value], spec, name, check_values=False)
        aliases = spec.get("aliases", {})
        if not isinstance(aliases, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in aliases.items()):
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
        values = value if kind == "list" else [value]
        if any(v not in spec["values"] for v in values):
            raise ValueError(f"{name}: value outside closed label set")


def read_prompt(cfg, name):
    return (Path(cfg["data"]["prompts_dir"]) / f"{name}.txt").read_text(encoding="utf-8").strip()
