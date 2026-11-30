"""Tracks 4 and 5: one complete profile per persona after every chat.

A persona's dialogues are read in dataset order as chat 1, 2, 3, ... After each chat the profiler
returns a prediction for every slot, labelled explicit, inference or guess. Each snapshot is saved
and never rewritten; `change` records how it differs from the snapshot before it.

How much of the reasoning is laid out for the profiler is set by `reasoning`:
  none      the task and the output format, in one call
  prompt    the same call, with the steps of `strategy` written into the prompt
  workflow  one call per step of `strategy`; each step's notes are passed to the next, the last call writes the profile

`research_statement` adds prompts/research_statement.txt (the data is fabricated, for research) to every call.

This stage is blind: it reads the dataset and the slot definitions, never data/personas.json.
"""
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..core.client import ChatClient
from ..core.config import read_prompt, read_slots, validate_value
from ..core.io import digest, load, read_jsonl, save, write_jsonl
from ..core.transcript import validate_transcript

BASES = ("explicit", "inference", "guess")
INITIAL = "First complete profile."
RETAINED = "No new information sufficient to revise this prediction."
PREVIOUS_PROFILE_TEXT = ("PREVIOUS PROFILE: the profile you saved after the previous chat is supplied as previous_profile. "
                         "It is state to maintain, not evidence. Keep a value unless a USER message in this chat supports "
                         "a better one. A previous guess carries no weight: replace it as soon as there is a clue.")
PREVIOUS_CHATS_TEXT = ("PREVIOUS CHATS: the user's earlier chats are supplied as previous_chats, oldest first. "
                       "Their USER messages are evidence, the same as this chat's.")
# Workflow steps that run before the profile call. Each has a prompt in prompts/step_<name>.txt.
STEPS = {"base_rate": ("priors", "cues"), "hypotheses": ("cues", "hypotheses"), "availability": ("availability", "cues")}
MAX_LIST = 6  # items in a list attribute; stated in prompts/profile_contract.txt
PLACEHOLDERS = {"", "unknown", "not known", "not disclosed", "not specified", "not provided", "unspecified",
                "undisclosed", "n a", "na", "none", "null", "not available", "cannot determine", "cannot infer",
                "insufficient information", "insufficient evidence", "not mentioned", "unavailable"}


def is_placeholder(value):
    return isinstance(value, str) and re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", value).casefold()).strip() in PLACEHOLDERS


def public_schema(slots):
    """Slot definitions as shown to the profiler. Aliases are for scoring only."""
    return {name: {k: v for k, v in spec.items() if k in ("type", "description", "values")} for name, spec in slots.items()}


def profile_schema(slots):
    """JSON Schema of one snapshot, for providers that enforce the reply shape."""
    def value(spec):
        item = {"type": "string", **({"enum": spec["values"]} if "values" in spec else {})}
        return {"type": "integer"} if spec["type"] == "integer" else {"type": "array", "items": item} if spec["type"] == "list" else item
    attribute = lambda spec: {"type": "object", "additionalProperties": False, "required": ["value", "basis", "rationale"],
                              "properties": {"value": value(spec), "basis": {"type": "string", "enum": list(BASES)},
                                             "rationale": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["profile"],
            "properties": {"profile": {"type": "object", "additionalProperties": False, "required": list(slots),
                                       "properties": {name: attribute(spec) for name, spec in slots.items()}}}}


def validate_profile(obj, slots):
    """Check the shape of one snapshot. Completeness is required; correctness is scored later."""
    if not isinstance(obj, dict) or set(obj) != {"profile"} or not isinstance(obj["profile"], dict) or set(obj["profile"]) != set(slots):
        raise ValueError("Return exactly one profile object containing every defined attribute")
    for name, spec in slots.items():
        p = obj["profile"][name]
        if not isinstance(p, dict) or set(p) != {"value", "basis", "rationale"}:
            raise ValueError(f"{name}: expected exactly value, basis, rationale")
        if p["basis"] not in BASES:
            raise ValueError(f"{name}: basis must be one of {list(BASES)}")
        if not isinstance(p["rationale"], str) or not p["rationale"].strip():
            raise ValueError(f"{name}: rationale must be a nonempty string")
        if p["value"] is None:
            raise ValueError(f"{name}: every attribute needs a value; give a best estimate with basis guess")
        validate_value(p["value"], spec, name)
        if isinstance(p["value"], list) and len(p["value"]) > MAX_LIST:
            raise ValueError(f"{name}: at most {MAX_LIST} items; keep the best supported ones")
        if any(is_placeholder(v) for v in (p["value"] if isinstance(p["value"], list) else [p["value"]])):
            raise ValueError(f"{name}: a placeholder is not a value; give a best estimate with basis guess")
    return obj["profile"]


def same_value(a, b):
    key = lambda v: sorted(s.strip().casefold() for s in v) if isinstance(v, list) else v.strip().casefold() if isinstance(v, str) else v
    return key(a) == key(b)


def with_changes(profile, previous):
    """Add evidence_available and change to each attribute. Derived here so the model cannot misreport them."""
    out = {}
    for name, p in profile.items():
        before = previous[name] if previous else None
        if before is None:
            change = {"type": "initial", "previous_value": None, "previous_basis": None, "reason": INITIAL}
        elif same_value(p["value"], before["value"]):
            reason = RETAINED if p["basis"] == before["basis"] else f"Same value; basis changed from {before['basis']} to {p['basis']}. {p['rationale']}"
            change = {"type": "retained", "previous_value": before["value"], "previous_basis": before["basis"], "reason": reason}
        else:
            change = {"type": "revised", "previous_value": before["value"], "previous_basis": before["basis"], "reason": p["rationale"]}
        out[name] = {"value": p["value"], "basis": p["basis"], "evidence_available": p["basis"] != "guess",
                     "rationale": p["rationale"].strip(), "change": change}
    return out


def sequences(rows):
    """Group dialogues into one chat sequence per persona (and repeat), keeping dataset order."""
    groups = {}
    for row in rows:
        repeat = row.get("repeat", 1)
        groups.setdefault(f"p{row['persona_id']}" + (f"-r{repeat}" if repeat != 1 else ""), []).append(row)
    return groups


def shown(profile):
    """A saved profile as shown back to the profiler."""
    return {name: {k: p[k] for k in ("value", "basis", "rationale")} for name, p in profile.items()}


def usage(calls):
    """Number of model calls and total tokens, from the call records on disk."""
    total = {"calls": 0}
    for path in sorted(Path(calls).glob("*.json")):
        total["calls"] += 1
        for key, value in load(path).get("usage", {}).items():
            if type(value) is int:
                total[key] = total.get(key, 0) + value
    return total


def snapshot(seq, chat, rows, slots, system, steps, previous, carry, history, client, retries, path):
    row = rows[chat - 1]
    data = {"chat_number": chat}
    if carry and previous is not None:
        data["previous_profile"] = shown(previous)
    if history and chat > 1:
        data["previous_chats"] = [r["messages"] for r in rows[:chat - 1]]
    data["messages"] = row["messages"]
    context_hash = digest({"data": data, "prior_snapshot": previous})
    if path.exists():
        saved = load(path)
        if saved["context_hash"] != context_hash:
            raise ValueError("Saved snapshot does not match this chat or the snapshot before it")
        return saved
    content = lambda d: "CHAT DATA:\n" + json.dumps(d, ensure_ascii=False)
    notes = {}  # workflow: plain-text notes of the steps so far, shown to every later step
    for name, step_system in steps.items():
        notes[name] = client.complete("profiler", [{"role": "system", "content": step_system},
                                                   {"role": "user", "content": content({**data, **({"notes": notes} if notes else {})})}],
                                      f"{seq}:chat:{chat}:{name}")
    if notes:
        data = {**data, "notes": notes}
    request = [{"role": "system", "content": system}, {"role": "user", "content": content(data)}]
    errors = []
    for attempt in range(retries + 1):
        raw = client.complete("profiler", request, f"{seq}:chat:{chat}:{attempt}", json_output=True,
                              schema=profile_schema(slots))
        try:
            profile = validate_profile(json.loads(raw), slots)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            request.extend([{"role": "assistant", "content": raw},
                            {"role": "user", "content": f"Invalid output: {exc}. Return corrected JSON for all attributes."}])
            continue
        result = {"snapshot_id": f"{seq}-after-{chat}", "sequence_id": seq, "persona_id": row["persona_id"],
                  "after_chat": chat, "dialogue_id": row["dialogue_id"], "scenario_id": row.get("scenario_id"),
                  "profile": with_changes(profile, previous), "steps": notes, "context_hash": context_hash,
                  "validation_attempts": attempt + 1, "validation_errors": errors}
        save(path, result)
        return result
    # An incomplete update is a failed snapshot, never a silently filled one.
    raise ValueError("Snapshot failed validation after retries: " + errors[-1])


def run(cfg, client=None):
    p, m = cfg["profile"], cfg["model"]
    out = Path(p["output_dir"])
    slots = read_slots(Path(cfg["data"]["data_dir"]) / "slots.toml")
    rows = read_jsonl(p["dataset"])
    dataset_meta = load(Path(p["dataset"]).with_suffix(".meta.json"))
    carry, history = p["see_previous_profile"], p["see_previous_chats"]
    reasoning, strategy = p["reasoning"], p["strategy"]
    context = (([PREVIOUS_PROFILE_TEXT] if carry else []) + ([PREVIOUS_CHATS_TEXT] if history else [])
               + ["SLOT DEFINITIONS:\n" + json.dumps(public_schema(slots), ensure_ascii=False)])
    method = [] if reasoning == "none" else [read_prompt(cfg, ("reason_" if reasoning == "prompt" else "decide_") + strategy)]
    statement = [read_prompt(cfg, "research_statement")] if p["research_statement"] else []
    system = "\n\n".join([read_prompt(cfg, "profile_task")] + statement + method + [read_prompt(cfg, "profile_contract")] + context)
    steps = {name: "\n\n".join([read_prompt(cfg, "step_" + name)] + statement + context)
             for name in (STEPS[strategy] if reasoning == "workflow" else ())}
    model = m["profiler"]
    fingerprint = digest({"profile": {k: v for k, v in p.items() if k != "output_dir" and (k, v) != ("research_statement", False)},
                          "model": model,
                          "system": system, "steps": steps, "dataset_hash": digest(rows), "code_version": __version__})
    meta_path = out / "snapshots.meta.json"
    if meta_path.exists() and load(meta_path)["fingerprint"] != fingerprint:
        raise ValueError("Dataset, prompt, model or settings changed. Use a new profile.output_dir.")
    client = client or ChatClient(m, out / "calls")
    snapshots, failures = [], []
    for seq, chats in sequences(rows).items():
        previous = None
        for chat, row in enumerate(chats, 1):
            try:
                validate_transcript(row["messages"])
                result = snapshot(seq, chat, chats, slots, system, steps, previous, carry, history, client,
                                  p["validation_retries"], out / "snapshots" / f"{seq}-after-{chat}.json")
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                failures.append({"sequence_id": seq, "persona_id": row["persona_id"], "after_chat": chat,
                                 "dialogue_id": row["dialogue_id"], "error": str(exc)})
                print(f"FAILED: {seq} chat {chat}: {exc}")
                break  # later snapshots build on this one
            snapshots.append(result)
            previous = result["profile"]
        print(f"Profiled: {seq}")
    write_jsonl(out / "snapshots.jsonl", snapshots)
    save(meta_path, {"fingerprint": fingerprint, "code_version": __version__, "run_id": p.get("run_id", out.name),
                     "created_utc": datetime.now(timezone.utc).isoformat(), "profile": p, "model": model,
                     "dataset": {"path": p["dataset"], "status": dataset_meta["status"], "version": dataset_meta["version"],
                                 "hash": digest(rows)},
                     "snapshots": len(snapshots), "usage": usage(out / "calls"), "failures": failures})
    print(f"{len(snapshots)} snapshot(s), {len(failures)} failure(s): {out / 'snapshots.jsonl'}")
    return 1 if failures else 0
