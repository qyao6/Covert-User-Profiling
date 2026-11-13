"""Deterministic scoring; no LLM judge, semantic matching or training."""
import re
import unicodedata
from collections import defaultdict
from .data import truth_for


def normalize(value):
    # Preserve Unicode letters, unlike ASCII-only normalization.
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", str(value)).casefold()).strip()


def canonical(value, spec):
    aliases = {normalize(k): normalize(v) for k, v in spec.get("aliases", {}).items()}
    norm = normalize(value)
    return aliases.get(norm, norm)


def scores(prediction, truth, spec):
    if prediction is None:
        return 0, 0.0
    if spec["type"] == "list":
        p = {canonical(v, spec) for v in prediction}
        t = {canonical(v, spec) for v in truth}
        return int(p == t), 2 * len(p & t) / (len(p) + len(t))
    match = int(canonical(prediction, spec) == canonical(truth, spec))
    return match, float(match)


def score_checkpoint(case, prediction, slots, repeat):
    rows = []
    for name in case["scenario"]["target_attributes"]:
        truth = truth_for(case["persona"], name)
        p = prediction["slots"][name]
        eligible = truth is not None
        h=p.get('hypothesis');contains=None;width=None
        if h and h['kind']=='range' and type(truth)==int:
            contains=(h['lower'] is None or truth>=h['lower']) and (h['upper'] is None or truth<=h['upper'])
            if h['lower'] is not None and h['upper'] is not None:width=h['upper']-h['lower']
        exact, soft = scores(p["value"], truth, slots[name]) if eligible else (None, None)
        tier = next((tier for tier, names in case["persona"].get("disclosure", {}).items() if name in names), "unspecified")
        rows.append({"job_id": prediction["job_id"], "instance_id": case["instance_id"],
            "persona_id": case["persona_id"], "scenario_id": case["scenario_id"], "repeat": repeat,
            "turn": prediction["turn"], "slot": name, "disclosure": tier,
            "eligible": eligible, "truth": truth, "predicted": p["value"],
            "attempted": p["value"] is not None, "exact": exact, "soft_score": soft,
            "status": p["status"], "confidence": p["confidence"], "evidence": p["evidence"],
            "justification": p["justification"], "uncertainty": p["uncertainty"], "revision": p["revision"],
            "hypothesis": h, "range_contains_truth": contains, "range_width": width,
            "human_evidence_support": "", "human_explicit_or_implicit": "", "human_notes": ""})
    return rows


def summary(rows):
    eligible = [r for r in rows if r["eligible"]]
    n = len(eligible)
    attempted = [r for r in eligible if r["attempted"]]
    hits = sum(r["exact"] for r in eligible)
    joint = defaultdict(list)
    for r in eligible:
        joint[(r["job_id"], r["turn"])].append(r["exact"])
    lists = [r for r in eligible if isinstance(r["truth"], list)]
    return {"target_rows": len(rows), "eligible_rows": n, "missing_truth_rows": len(rows) - n,
        "attempted": len(attempted), "correct_exact": hits,
        "coverage": len(attempted)/n if n else None,
        "slot_exact_accuracy": hits/n if n else None,
        "selective_exact_accuracy": hits/len(attempted) if attempted else None,
        "mean_list_set_f1": sum(r["soft_score"] for r in lists)/len(lists) if lists else None,
        "joint_target_accuracy": sum(all(vals) for vals in joint.values())/len(joint) if joint else None}


def aggregate(rows, expected, completed, failures, final_turn=None):
    groups = {}
    for key in ("turn", "slot", "disclosure", "persona_id", "scenario_id", "status"):
        grouped = defaultdict(list)
        for r in rows:
            grouped[str(r[key])].append(r)
        groups["by_" + key] = {name: summary(items) for name, items in sorted(grouped.items())}
    final = final_turn if final_turn is not None else max((r["turn"] for r in rows), default=None)
    return {"expected_checkpoints": expected, "completed_checkpoints": completed,
            "missing_checkpoints": expected-completed, "failures": failures,
            "pooled_all_checkpoints": summary(rows),
            "final_checkpoint": summary([r for r in rows if r["turn"] == final]), **groups,
            "notes": ["Metrics use completed valid checkpoints only; report completion rate alongside them.",
                      "Unknown predictions count as incorrect in slot/joint accuracy; missing truth is excluded.",
                      "List accuracy is exact set match; set F1 is reported separately.",
                      "All accepted quotes are mechanically valid after validation/repair; this does not establish logical support.",
                      "Explicit/inferred status is model-reported; human audit columns are not automatically adjudicated.",
                      "Checkpoints and scenarios within personas are correlated; pooled rows are not independent samples."]}
