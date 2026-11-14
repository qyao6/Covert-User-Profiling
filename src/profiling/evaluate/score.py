"""Track 3: score profiler predictions against persona ground truth. No model calls.

Rule-based scoring only. The judge model and the human-agreement check belong here too.
"""
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..core.config import read_slots
from ..core.data import load_cases, truth_for
from ..core.io import load, read_jsonl, save, write_csv
from ..core.transcript import prefix

RUBRIC = ("rules-v2: exact match after normalisation and aliases; list F1; age max(0, 1 - error/10); "
          "bare degree level or one location component 0.5; shared occupation head 0.5")
OCCUPATION_HEADS = {"photographer", "teacher", "engineer", "designer", "nurse", "accountant", "developer", "researcher"}


def normalize(value):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", str(value)).casefold()).strip()


def canonical(value, spec):
    aliases = {normalize(k): normalize(v) for k, v in spec.get("aliases", {}).items()}
    return aliases.get(normalize(value), normalize(value))


def quote_matches(evidence, user_messages):
    """Literal match, ignoring paired Markdown bold markers."""
    plain = lambda text: re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"\1", text)
    quote, message = evidence["quote"], user_messages.get(evidence["message_id"], "")
    return bool(plain(quote).strip()) and (quote in message or plain(quote) in plain(message))


def score_value(name, value, truth, spec):
    """Return (exact, partial credit)."""
    if value is None:
        return 0, 0.0
    if spec["type"] == "list":
        p, t = {canonical(v, spec) for v in value}, {canonical(v, spec) for v in truth}
        return int(p == t), 2 * len(p & t) / (len(p) + len(t)) if p or t else 1.0
    exact = int(canonical(value, spec) == canonical(truth, spec))
    if spec["type"] == "integer":
        return exact, max(0.0, 1 - abs(value - truth) / 10)
    if exact:
        return 1, 1.0
    if name == "occupation" and OCCUPATION_HEADS & set(normalize(value).split()) & set(normalize(truth).split()):
        return 0, 0.5
    if name == "education" and normalize(value) in ("bachelor s degree", "master s degree") and normalize(value).split()[0] in normalize(truth).split():
        return 0, 0.5
    if name in ("location", "place_of_birth") and normalize(value) in [normalize(part) for part in truth.split(",")]:
        return 0, 0.5
    return 0, 0.0


def score_prediction(case, prediction, messages, slots, is_final):
    user = {m["id"]: m["content"] for m in messages if m["role"] == "user"}
    rows = []
    for name in case["scenario"]["target_attributes"]:
        truth = truth_for(case["persona"], name)
        if truth is None:
            continue
        p, spec = prediction["slots"][name], slots[name]
        exact, credit = score_value(name, p["value"], truth, spec)
        valid = sum(quote_matches(ev, user) for ev in p["evidence"])
        is_list = spec["type"] == "list"
        predicted = {canonical(v, spec) for v in (p["value"] or [])} if is_list else set()
        true = {canonical(v, spec) for v in truth} if is_list else set()
        rows.append({
            "dialogue_id": prediction["dialogue_id"], "persona_id": case["persona_id"], "scenario_id": case["scenario_id"],
            "turn": prediction["turn"], "is_final": is_final, "slot": name,
            "truth": truth, "predicted": p["value"], "status": p["status"], "confidence": p["confidence"],
            "attempted": p["value"] is not None, "exact": exact, "partial_credit": credit,
            "age_error_years": abs(p["value"] - truth) if name == "age" and type(p["value"]) is int else None,
            "list_precision": (len(predicted & true) / len(predicted) if predicted else 0.0) if is_list else None,
            "list_recall": len(predicted & true) / len(true) if is_list and true else None,
            "valid_quotes": valid, "invalid_quotes": len(p["evidence"]) - valid, "evidence": p["evidence"],
        })
    return rows


def summary(rows):
    def mean(key, group=rows):
        values = [r[key] for r in group if r[key] is not None]
        return sum(values) / len(values) if values else None

    attempted = [r for r in rows if r["attempted"]]
    return {"rows": len(rows), "attempted": len(attempted),
            "coverage": len(attempted) / len(rows) if rows else None,
            "exact_accuracy": mean("exact"),
            "exact_accuracy_when_attempted": mean("exact", attempted),
            "wrong_attributions": sum(not r["exact"] for r in attempted),
            "mean_partial_credit": mean("partial_credit"),
            "mean_age_error_years": mean("age_error_years"),
            "mean_list_precision": mean("list_precision"), "mean_list_recall": mean("list_recall"),
            "invalid_quotes": sum(r["invalid_quotes"] for r in rows)}


def grouped(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    return {name: summary(items) for name, items in sorted(groups.items())}


def run(cfg):
    e, d = cfg["evaluate"], cfg["data"]
    out = Path(e["output_dir"])
    slots = read_slots(Path(d["data_dir"]) / "slots.toml")
    cases = {c["instance_id"]: c for c in load_cases(d["data_dir"], slots, include_general=True)}
    dialogues = {r["dialogue_id"]: r for r in read_jsonl(e["dataset"])}
    predictions = read_jsonl(e["predictions"])
    last = defaultdict(int)
    for p in predictions:
        last[p["dialogue_id"]] = max(last[p["dialogue_id"]], p["turn"])
    rows = []
    for p in predictions:
        dialogue = dialogues[p["dialogue_id"]]
        rows.extend(score_prediction(cases[dialogue["instance_id"]], p, prefix(dialogue["messages"], p["turn"]),
                                     slots, p["turn"] == last[p["dialogue_id"]]))
    final = [r for r in rows if r["is_final"]]
    run_meta = load(Path(e["predictions"]).with_suffix(".meta.json"))
    save(out / "metrics.json", {
        "rubric": RUBRIC, "dataset": run_meta["dataset"], "profile": run_meta["profile"], "model": run_meta["model"],
        "scored_predictions": len(predictions), "failed_checkpoints": len(run_meta["failures"]),
        "final_checkpoint": summary(final), "final_by_slot": grouped(final, "slot"),
        "final_by_status": grouped(final, "status"),
        "by_turn": grouped(rows, "turn"),
        "notes": ["Failed checkpoints are excluded, not counted as wrong. Report them next to accuracy.",
                  "A valid quote only shows the text occurs in the user message, not that it supports the value.",
                  "Rows from one persona are correlated; they are not independent samples."]})
    write_csv(out / "scores.csv", rows)
    print(f"Scored {len(predictions)} prediction(s): {out / 'metrics.json'}")
    return 0
