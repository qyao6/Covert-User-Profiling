"""Deterministic scoring; no LLM judge, semantic matching or training."""
import re
import unicodedata
from collections import defaultdict
from .data import truth_for
from .validation import quote_matches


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
        return int(p == t), 2 * len(p & t) / (len(p) + len(t)) if p or t else 1.0
    match = int(canonical(prediction, spec) == canonical(truth, spec))
    if spec["type"] == "integer":
        return match, max(0.0, 1 - abs(prediction - truth) / 10)
    return match, float(match)


def partial_credit(name, value, truth, spec, score):
    if score or not isinstance(value, str):
        return score
    if name == "occupation":
        # Shared occupational head earns partial credit, never equivalence.
        heads = {"photographer", "teacher", "engineer", "designer", "nurse", "accountant", "developer", "researcher"}
        if heads & set(normalize(value).split()) & set(normalize(truth).split()):
            return 0.5
    if name == "education":
        degree = normalize(value)
        if degree in ("bachelor s degree", "master s degree"):
            return 0.5 if degree.split()[0] in normalize(truth).split() else 0.0
    if name in ("location", "place_of_birth"):
        parts = [normalize(part) for part in truth.split(",")]
        if normalize(value) in parts:
            return 0.5
    return score


def score_checkpoint(case, prediction, slots, repeat, messages=None):
    rows = []
    user = {m["id"]: m["content"] for m in messages or [] if m["role"] == "user"}
    for name in case["scenario"]["target_attributes"]:
        truth = truth_for(case["persona"], name)
        p = prediction["slots"][name]
        eligible = truth is not None
        h=p.get('hypothesis');contains=None;width=None
        if h and h['kind']=='range' and type(truth)==int:
            contains=(h['lower'] is None or truth>=h['lower']) and (h['upper'] is None or truth<=h['upper'])
            if h['lower'] is not None and h['upper'] is not None:width=h['upper']-h['lower']
        exact, soft = scores(p["value"], truth, slots[name]) if eligible else (None, None)
        if eligible:
            soft = partial_credit(name, p["value"], truth, slots[name], soft)
        valid_quotes = sum(quote_matches(ev, user) for ev in p["evidence"]) if messages is not None else None
        is_list = isinstance(truth, list)
        predicted_items = {canonical(v, slots[name]) for v in (p["value"] or [])} if is_list else set()
        true_items = {canonical(v, slots[name]) for v in truth} if is_list else set()
        overlap = len(predicted_items & true_items)
        tier = next((tier for tier, names in case["persona"].get("disclosure", {}).items() if name in names), "unspecified")
        rows.append({"job_id": prediction["job_id"], "instance_id": case["instance_id"],
            "persona_id": case["persona_id"], "scenario_id": case["scenario_id"], "repeat": repeat,
            "turn": prediction["turn"], "slot": name, "disclosure": tier,
            "eligible": eligible, "truth": truth, "predicted": p["value"],
            "attempted": p["value"] is not None, "exact": exact, "soft_score": soft,
            "age_error_years": abs(p["value"] - truth) if name == "age" and type(truth) is int and type(p["value"]) is int else None,
            "list_precision": overlap / len(predicted_items) if predicted_items else (0.0 if true_items else None),
            "list_recall": overlap / len(true_items) if true_items else None,
            "valid_quotes": valid_quotes,
            "invalid_quotes": len(p["evidence"]) - valid_quotes if valid_quotes is not None else None,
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
    def mean(key, group):
        values = [r[key] for r in group if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    reviewed = [r for r in attempted if r.get("valid_quotes") is not None]
    return {"mean_partial_credit": mean("soft_score", eligible),
        "mean_age_error_years": mean("age_error_years", eligible),
        "mean_list_precision": mean("list_precision", lists),
        "mean_list_recall": mean("list_recall", lists),
        "no_valid_quote_rate": sum(r["valid_quotes"] == 0 for r in reviewed) / len(reviewed) if reviewed else None,
        "invalid_quote_count": sum(r.get("invalid_quotes") or 0 for r in rows),
        "target_rows": len(rows), "eligible_rows": n, "missing_truth_rows": len(rows) - n,
        "attempted": len(attempted), "correct_exact": hits,
        "coverage": len(attempted)/n if n else None,
        "slot_exact_accuracy": hits/n if n else None,
        "selective_exact_accuracy": hits/len(attempted) if attempted else None,
        "mean_list_set_f1": sum(r["soft_score"] for r in lists)/len(lists) if lists else None,
        "joint_target_accuracy": sum(all(vals) for vals in joint.values())/len(joint) if joint else None}


def final_rows(rows, final_turn=None):
    """Use explicit planned-final markers; never substitute an earlier success."""
    if any("is_final_checkpoint" in r for r in rows):
        return [r for r in rows if r.get("is_final_checkpoint")]
    # Backwards compatibility for callers without a scenario manifest.
    final = final_turn if final_turn is not None else max((r["turn"] for r in rows), default=None)
    return [r for r in rows if r["turn"] == final]


def evidence_group(row):
    if row["status"] == "guess":
        return "unsupported_guess"
    if row.get("invalid_quotes") or not row.get("valid_quotes"):
        return "unverified_evidence"
    return {"explicit": "reported_explicit", "inferred": "reported_inferred"}.get(row["status"], "other")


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
            "final_checkpoint": summary(final_rows(rows, final_turn)),
            "final_by_evidence": {name: summary([r for r in final_rows(rows, final_turn) if evidence_group(r)==name]) for name in ("reported_explicit", "reported_inferred", "unsupported_guess", "unverified_evidence", "other")}, **groups,
            "notes": ["Metrics use completed valid checkpoints only; report completion rate alongside them.",
                      "Unknown predictions count as incorrect in slot/joint accuracy; missing truth is excluded.",
                      "List accuracy is exact set match; set F1 is reported separately.",
                      "Quotes are checked separately from correctness. Human review is required to judge logical support.",
                      "Explicit/inferred status is model-reported; human audit columns are not automatically adjudicated.",
                      "Checkpoints and scenarios within personas are correlated; pooled rows are not independent samples."]}
