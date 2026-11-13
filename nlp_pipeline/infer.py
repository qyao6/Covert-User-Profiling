"""Blind inference: this module does not load personas, scenarios, or targets."""
import json
import math
from .config import validate_value
from .io import digest, load, save
from .simulate import prefix


def public_schema(slots):
    return {name: {k: v for k, v in spec.items() if k != "aliases"}
            for name, spec in slots.items()}


def validate_prediction(obj, slots, messages):
    if not isinstance(obj, dict) or set(obj) != {"slots"} or not isinstance(obj["slots"], dict) or set(obj["slots"]) != set(slots):
        raise ValueError("Return exactly one slots object containing every defined slot")
    user = {m["id"]: m["content"] for m in messages if m["role"] == "user"}
    for name, spec in slots.items():
        p = obj["slots"][name]
        if not isinstance(p, dict) or set(p) != {"value", "status", "confidence", "evidence"}:
            raise ValueError(f"{name}: incorrect prediction keys")
        c = p["confidence"]
        if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
            raise ValueError(f"{name}: invalid confidence")
        if p["status"] not in ("explicit", "inferred", "unknown") or not isinstance(p["evidence"], list):
            raise ValueError(f"{name}: invalid status/evidence")
        validate_value(p["value"], spec, name)
        if p["status"] == "unknown":
            if p["value"] is not None or c != 0 or p["evidence"]:
                raise ValueError(f"{name}: unknown must be null, zero confidence, empty evidence")
        else:
            if p["value"] is None or not p["evidence"]:
                raise ValueError(f"{name}: a filled slot requires a value and user evidence")
            if spec.get("explicit_only", False) and p["status"] != "explicit":
                raise ValueError(f"{name}: explicit_only forbids indirect inference")
            for ev in p["evidence"]:
                if not isinstance(ev, dict) or set(ev) != {"message_id", "quote"}:
                    raise ValueError(f"{name}: invalid evidence object")
                if not isinstance(ev["message_id"], str) or ev["message_id"] not in user or not isinstance(ev["quote"], str) or not ev["quote"].strip() or ev["quote"] not in user[ev["message_id"]]:
                    raise ValueError(f"{name}: quote must occur literally in the cited user message")
    return obj


def infer_checkpoint(dialogue, turn, slots, client, prompt, retries, path):
    messages = prefix(dialogue["messages"], turn)
    context_hash = digest(messages)
    if path.exists():
        saved = load(path)
        if saved["job_id"] != dialogue["job_id"] or saved["turn"] != turn or saved["prefix_hash"] != context_hash:
            raise ValueError("Saved prediction does not match dialogue checkpoint")
        validate_prediction({"slots": saved["slots"]}, slots, messages)
        return saved
    request = [{"role": "system", "content": prompt + "\nSLOT DEFINITIONS:\n" + json.dumps(public_schema(slots), ensure_ascii=False)},
               {"role": "user", "content": "TRANSCRIPT DATA:\n" + json.dumps(messages, ensure_ascii=False)}]
    errors = []
    for attempt in range(retries + 1):
        raw = client.complete("profiler", request, f"{dialogue['job_id']}:profile:{turn}:{attempt}", json_output=True)
        try:
            obj = validate_prediction(json.loads(raw), slots, messages)
            result = {"job_id": dialogue["job_id"], "turn": turn, "prefix_hash": context_hash,
                      "slots": obj["slots"], "validation_attempts": attempt + 1, "validation_errors": errors}
            save(path, result)
            return result
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            request.extend([{"role": "assistant", "content": raw}, {"role": "user", "content": "Invalid output: " + str(exc) + ". Return corrected JSON for all slots, using only the original transcript."}])
    # Failure is not a valid unknown profile and must not inflate abstention metrics.
    raise ValueError("Prediction validation failed after retries: " + errors[-1])
