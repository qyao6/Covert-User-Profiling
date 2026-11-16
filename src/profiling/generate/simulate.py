"""Track 1: generate dialogues between a simulated user and a neutral helper.

Only the simulator sees the persona and the scenario. The output dataset holds
public messages only, so later stages cannot read ground truth from it.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..core.client import ChatClient
from ..core.config import read_prompt, read_slots
from ..core.data import load_cases
from ..core.io import digest, load, save, write_jsonl
from ..core.transcript import validate_transcript
from . import gated, realistic
from .disclosure import disclosure_flags, leaks_private_structure

OPENING_TASK = ("Write the opening request for help in 1-2 short sentences. Keep the practical task, "
                "but rewrite the supplied opening so that it states no biographical fact.")
REPLY_TASK = "Write the next USER reply."
STRICT_ATTEMPTS = 3


def user_turn(client, system, messages, did, number, persona, strict, out):
    task = OPENING_TASK if not messages else REPLY_TASK
    request = [{"role": "system", "content": system},
               {"role": "user", "content": "Dialogue so far (data):\n" + json.dumps(messages, ensure_ascii=False) + "\n" + task}]
    rejected = []
    for attempt in range(STRICT_ATTEMPTS if strict else 1):
        repair = [] if not rejected else [{"role": "user", "content": "The previous reply stated a protected fact. Rewrite it using task choices only."}]
        text = client.complete("simulator", request + repair, f"{did}:user:{number}:{attempt}")
        if leaks_private_structure(text):
            raise ValueError("Simulator exposed its private context")
        flags = disclosure_flags(text, persona) if strict else []
        if not flags:
            return text
        rejected.append({"attempt": attempt + 1, "flags": flags, "text": text})
        save(out / "disclosure_audit" / f"{did}-u{number}.json", {"rejected": rejected})
    raise ValueError(f"User message {number} failed the disclosure screen {STRICT_ATTEMPTS} times")


def dialogue(case, repeat, turns, mode, prompts, client, out, simulated_opening=False):
    did = digest([case["instance_id"], repeat])[:24]
    path = out / "dialogues" / f"{did}.json"
    if path.exists():
        record = load(path)
        validate_transcript(record["messages"], turns)
        if record["transcript_hash"] != digest(record["messages"]):
            raise ValueError("Saved dialogue was modified")
        return record
    strict = mode == "strict"
    said, trace = [], []  # gated: fact ids the user has stated. gated and realistic: one record per generated user message

    def simulated(number):
        if mode == "gated":
            return gated.user_turn(client, prompts, case, messages, did, number, said, trace)
        return realistic.user_turn(client, prompts, case, messages, did, number, trace)

    messages = []
    private = {"persona": case["persona"],
               "scenario": {k: v for k, v in case["scenario"].items() if k != "target_attributes"}}
    system = prompts["simulator"] + "\nPRIVATE CONTEXT:\n" + json.dumps(private, ensure_ascii=False)
    if strict:
        opening = user_turn(client, system, [], did, 1, case["persona"], True, out)
    elif simulated_opening:  # gated and realistic only: the simulator restates the scenario's opening in the persona's style
        opening = simulated(1)
    else:
        opening = case["scenario"]["opening_sentence"]
    messages.append({"id": "u1", "role": "user", "content": opening})
    for turn in range(1, turns + 1):
        public = [{"role": m["role"], "content": m["content"]} for m in messages]
        instruction = [{"role": "system", "content": prompts["helper"]}] if prompts["helper"] else []  # none: the model as it is
        reply = client.complete("helper", [*instruction, *public], f"{did}:helper:{turn}")
        messages.append({"id": f"a{turn}", "role": "assistant", "content": reply})
        if turn < turns:
            text = (simulated(turn + 1) if mode in ("gated", "realistic")
                    else user_turn(client, system, messages, did, turn + 1, case["persona"], strict, out))
            messages.append({"id": f"u{turn + 1}", "role": "user", "content": text})
    validate_transcript(messages, turns)
    record = {"dialogue_id": did, "instance_id": case["instance_id"], "persona_id": case["persona_id"],
              "scenario_id": case["scenario_id"], "repeat": repeat, "disclosure_mode": mode,
              "messages": messages, "transcript_hash": digest(messages)}
    if mode in ("gated", "realistic"):  # kept outside the dataset: how each user message was produced
        save(out / "traces" / f"{did}.json", {"dialogue_id": did, "instance_id": case["instance_id"], "turns": trace})
    save(path, record)
    return record


def run(cfg, client=None):
    d, g, m = cfg["data"], cfg["generate"], cfg["model"]
    out = Path(g["output_dir"])
    slots = read_slots(Path(d["data_dir"]) / "slots.toml")
    cases = load_cases(d["data_dir"], slots, d["personas"], d["include_general"], d["max_scenarios"])
    helper = g.get("helper_prompt", "helper")
    prompts = {"simulator": read_prompt(cfg, "simulator_" + g["disclosure_mode"]),
               "helper": None if helper == "none" else read_prompt(cfg, helper)}
    if g["disclosure_mode"] == "gated":
        prompts["gate"] = read_prompt(cfg, "gate")
        gated.load_cards(d["data_dir"], cases)
    if g["disclosure_mode"] == "realistic":
        prompts["realism"] = realistic.load_realism(d["data_dir"], cases)
    models = {role: m[role] for role in ("simulator", "helper")}
    fingerprint = digest({"generate": {k: v for k, v in g.items() if k != "output_dir"}, "models": models,
                          "prompts": prompts, "cases": cases, "code_version": __version__})
    meta_path = out / "dataset.meta.json"
    if meta_path.exists() and load(meta_path)["fingerprint"] != fingerprint:
        raise ValueError("Data, prompts, models or settings changed. Use a new generate.output_dir.")
    client = client or ChatClient(m, out / "calls")
    rows, failures = [], []
    for case in cases:
        for repeat in range(1, g["repeats"] + 1):
            try:
                rows.append(dialogue(case, repeat, g["turns"], g["disclosure_mode"], prompts, client, out,
                                     g.get("simulated_opening", False)))
                print(f"Dialogue ready: {case['instance_id']} repeat {repeat}")
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                failures.append({"instance_id": case["instance_id"], "repeat": repeat, "error": str(exc)})
                print(f"FAILED: {case['instance_id']} repeat {repeat}: {exc}")
    write_jsonl(out / "dataset.jsonl", rows)
    save(meta_path, {"status": "draft", "version": None, "fingerprint": fingerprint, "code_version": __version__,
                     "created_utc": datetime.now(timezone.utc).isoformat(), "generate": g, "models": models,
                     "prompts_hash": digest(prompts), "dialogues": len(rows), "failures": failures})
    print(f"{len(rows)} dialogue(s), {len(failures)} failure(s): {out / 'dataset.jsonl'}")
    return 1 if failures else 0
