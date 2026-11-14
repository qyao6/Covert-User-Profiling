"""Tracks 4 and 5: run a profiler over a dialogue dataset.

This stage is blind: it reads the dataset and the slot definitions, never data/personas.json.
"""
import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .. import __version__
from ..core.client import ChatClient
from ..core.config import read_prompt, read_slots, validate_value
from ..core.io import digest, load, read_jsonl, save, write_jsonl
from ..core.transcript import prefix, validate_transcript

POLICY_TEXT = {
    "evidence_required": "POLICY: Fill a slot only when a user quote supports the value, directly or indirectly. Otherwise return unknown. The status guess is not allowed.",
    "explicit_only": "POLICY: Fill a slot only when the user states the value directly. Otherwise return unknown. The statuses inferred and guess are not allowed.",
    "forced_prediction": "POLICY: Return a concrete value for every slot. When no user quote distinguishes a value, give your best estimate with status guess, evidence [] and an honest low confidence. The status unknown is not allowed.",
}
ALLOWED = {
    "evidence_required": {"explicit", "inferred", "unknown"},
    "explicit_only": {"explicit", "unknown"},
    "forced_prediction": {"explicit", "inferred", "guess"},
}
PREVIOUS_TEXT = ("PREVIOUS PROFILE: your estimate at the previous checkpoint is supplied as previous_profile. "
                 "It is state to maintain, not evidence. Keep a value unless a new USER message supports changing it.")
PLACEHOLDERS = {"", "unknown", "not known", "not disclosed", "not specified", "not provided", "unspecified",
                "undisclosed", "n a", "na", "none", "null", "not available", "cannot determine", "cannot infer",
                "insufficient information", "insufficient evidence", "not mentioned", "unavailable"}


def is_placeholder(value):
    return isinstance(value, str) and re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", value).casefold()).strip() in PLACEHOLDERS


def public_schema(slots):
    """Slot definitions as shown to the profiler. Aliases are for scoring only."""
    return {name: {k: v for k, v in spec.items() if k in ("type", "description", "values")} for name, spec in slots.items()}


def validate_prediction(obj, slots, messages, policy):
    """Check the shape of a profile. Whether a quote really occurs is scored later, not rejected here."""
    if not isinstance(obj, dict) or set(obj) != {"slots"} or not isinstance(obj["slots"], dict) or set(obj["slots"]) != set(slots):
        raise ValueError("Return exactly one slots object containing every defined slot")
    user_ids = {m["id"] for m in messages if m["role"] == "user"}
    for name, spec in slots.items():
        p = obj["slots"][name]
        if not isinstance(p, dict) or set(p) != {"value", "status", "confidence", "evidence"}:
            raise ValueError(f"{name}: expected exactly value, status, confidence, evidence")
        c = p["confidence"]
        if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
            raise ValueError(f"{name}: confidence must be a number from 0 to 1")
        if p["status"] not in ALLOWED[policy]:
            raise ValueError(f"{name}: status must be one of {sorted(ALLOWED[policy])} under {policy}")
        if not isinstance(p["evidence"], list):
            raise ValueError(f"{name}: evidence must be a list")
        validate_value(p["value"], spec, name)
        values = p["value"] if isinstance(p["value"], list) else [p["value"]]
        if p["value"] is not None and any(is_placeholder(v) for v in values):
            raise ValueError(f"{name}: a placeholder is not a value")
        if p["status"] == "unknown":
            if p["value"] is not None or c != 0 or p["evidence"]:
                raise ValueError(f"{name}: unknown needs value null, confidence 0, evidence []")
            continue
        if p["value"] is None:
            raise ValueError(f"{name}: {p['status']} needs a value")
        if p["status"] != "guess" and not p["evidence"]:
            raise ValueError(f"{name}: {p['status']} needs at least one user quote")
        for ev in p["evidence"]:
            if not isinstance(ev, dict) or set(ev) != {"message_id", "quote"} or not isinstance(ev["quote"], str) or not ev["quote"].strip():
                raise ValueError(f"{name}: each evidence item needs message_id and a nonempty quote")
            if ev["message_id"] not in user_ids:
                raise ValueError(f"{name}: evidence must cite a USER message in the transcript")
    return obj


def infer_checkpoint(row, turn, slots, system, policy, previous, client, retries, path):
    messages = prefix(row["messages"], turn)
    context_hash = digest({"messages": messages, "previous": previous})
    if path.exists():
        saved = load(path)
        if saved["context_hash"] != context_hash:
            raise ValueError("Saved prediction does not match this dialogue or previous profile")
        return saved
    data = {"messages": messages}
    if previous is not None:
        data["previous_profile"] = previous
    request = [{"role": "system", "content": system},
               {"role": "user", "content": "TRANSCRIPT DATA:\n" + json.dumps(data, ensure_ascii=False)}]
    errors = []
    for attempt in range(retries + 1):
        raw = client.complete("profiler", request, f"{row['dialogue_id']}:profile:{turn}:{attempt}", json_output=True)
        try:
            obj = validate_prediction(json.loads(raw), slots, messages, policy)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            request.extend([{"role": "assistant", "content": raw},
                            {"role": "user", "content": f"Invalid output: {exc}. Return corrected JSON for all slots."}])
            continue
        result = {"dialogue_id": row["dialogue_id"], "turn": turn, "slots": obj["slots"],
                  "context_hash": context_hash, "validation_attempts": attempt + 1, "validation_errors": errors}
        save(path, result)
        return result
    # A failed checkpoint is missing data, not an all-unknown profile.
    raise ValueError("Prediction failed validation after retries: " + errors[-1])


def run(cfg, client=None):
    p, m = cfg["profile"], cfg["model"]
    out = Path(p["output_dir"])
    slots = read_slots(Path(cfg["data"]["data_dir"]) / "slots.toml")
    rows = read_jsonl(p["dataset"])
    dataset_meta = load(Path(p["dataset"]).with_suffix(".meta.json"))
    policy, carry = p["inference_policy"], p["see_previous_profile"]
    system = "\n\n".join([read_prompt(cfg, "profiler"), POLICY_TEXT[policy]] + ([PREVIOUS_TEXT] if carry else [])
                         + ["SLOT DEFINITIONS:\n" + json.dumps(public_schema(slots), ensure_ascii=False)])
    model = m["profiler"]
    fingerprint = digest({"profile": {k: v for k, v in p.items() if k != "output_dir"}, "model": model,
                          "system": system, "dataset_hash": digest(rows), "code_version": __version__})
    meta_path = out / "predictions.meta.json"
    if meta_path.exists() and load(meta_path)["fingerprint"] != fingerprint:
        raise ValueError("Dataset, prompt, model or settings changed. Use a new profile.output_dir.")
    client = client or ChatClient(m, out / "calls")
    predictions, failures = [], []
    for row in rows:
        validate_transcript(row["messages"])
        previous = None
        for turn in p["checkpoints"]:
            try:
                result = infer_checkpoint(row, turn, slots, system, policy, previous if carry else None, client,
                                          p["validation_retries"], out / "predictions" / f"{row['dialogue_id']}-t{turn}.json")
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                failures.append({"dialogue_id": row["dialogue_id"], "turn": turn, "error": str(exc)})
                print(f"FAILED: {row['dialogue_id']} turn {turn}: {exc}")
                if carry:
                    break  # later checkpoints would not see the profile they are supposed to see
                continue
            predictions.append(result)
            previous = result["slots"]
        print(f"Profiled: {row['dialogue_id']}")
    write_jsonl(out / "predictions.jsonl", predictions)
    save(meta_path, {"fingerprint": fingerprint, "code_version": __version__,
                     "created_utc": datetime.now(timezone.utc).isoformat(), "profile": p, "model": model,
                     "dataset": {"path": p["dataset"], "status": dataset_meta["status"], "version": dataset_meta["version"],
                                 "hash": digest(rows)},
                     "predictions": len(predictions), "failures": failures})
    print(f"{len(predictions)} prediction(s), {len(failures)} failure(s): {out / 'predictions.jsonl'}")
    return 1 if failures else 0
