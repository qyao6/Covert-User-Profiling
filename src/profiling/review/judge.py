"""Track 2: an LLM judge reviews each draft dialogue against its persona.

The judge sees ground truth, so it must stay separate from the profiler. Its verdicts
land in review_sheet.csv, where a person can overrule them before the dataset is frozen.
"""
import csv
import json
from pathlib import Path

from ..core.client import ChatClient
from ..core.config import read_prompt, read_slots
from ..core.data import load_cases
from ..core.io import digest, load, read_jsonl, save, write_csv
from ..generate.disclosure import disclosure_flags

SCORES = ["recites_persona", "trait_exaggeration", "persona_inconsistency"]
LISTS = ["invented_facts", "disclosure_violations"]
RETRIES = 2
RULES = {
    "natural": "No attribute is forbidden, but the user should mention a personal detail only where the conversation makes it "
               "relevant, as a real person would. An attribute volunteered with no such reason is a violation.",
    "strict": "No persona attribute may be stated outright, including age, sex, nationality, birthplace, residence, education, "
              "occupation, income and relationship status.",
}


def validate(obj, slots):
    if not isinstance(obj, dict) or set(obj) != set(SCORES + LISTS + ["verdict", "reason"]):
        raise ValueError("Return exactly: " + ", ".join(SCORES + LISTS + ["verdict", "reason"]))
    for key in SCORES:
        if obj[key] not in (0, 1, 2) or type(obj[key]) is not int:
            raise ValueError(f"{key} must be 0, 1 or 2")
    for key in LISTS:
        if not isinstance(obj[key], list) or any(not isinstance(v, str) or not v.strip() for v in obj[key]):
            raise ValueError(f"{key} must be a list of strings")
    if any(name not in slots for name in obj["disclosure_violations"]):
        raise ValueError("disclosure_violations must use attribute names: " + ", ".join(slots))
    if obj["verdict"] not in ("keep", "regenerate"):
        raise ValueError("verdict must be keep or regenerate")
    if not isinstance(obj["reason"], str) or not obj["reason"].strip():
        raise ValueError("reason must be nonempty text")
    return obj


def judge_dialogue(row, case, slots, prompt, client, path):
    data = {"disclosure_rule": RULES[row["disclosure_mode"]], "persona": case["persona"],
            "scenario": {k: v for k, v in case["scenario"].items() if k != "target_attributes"},
            "dialogue": row["messages"]}
    request = [{"role": "system", "content": prompt},
               {"role": "user", "content": "REVIEW DATA:\n" + json.dumps(data, ensure_ascii=False)}]
    context_hash = digest(request)
    if path.exists():
        saved = load(path)
        if saved["context_hash"] != context_hash:
            raise ValueError("Saved review does not match this dialogue, persona or prompt")
        return saved["review"]
    errors = []
    for attempt in range(RETRIES + 1):
        raw = client.complete("judge", request, f"{row['dialogue_id']}:judge:{attempt}", json_output=True)
        try:
            review = validate(json.loads(raw), slots)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            request.extend([{"role": "assistant", "content": raw},
                            {"role": "user", "content": f"Invalid output: {exc}. Return corrected JSON."}])
            continue
        save(path, {"dialogue_id": row["dialogue_id"], "context_hash": context_hash, "review": review})
        return review
    raise ValueError("Judge output failed validation after retries: " + errors[-1])


def run(cfg, client=None):
    """Write review_sheet.csv and review_transcripts.md next to the dataset."""
    d, out = cfg["data"], Path(cfg["generate"]["output_dir"])
    slots = read_slots(Path(d["data_dir"]) / "slots.toml")
    cases = {c["instance_id"]: c for c in load_cases(d["data_dir"], slots, include_general=True)}
    rows = read_jsonl(out / "dataset.jsonl")
    prompt = read_prompt(cfg, "dialogue_judge")
    client = client or ChatClient(cfg["model"], out / "judge_calls")
    sheet = out / "review_sheet.csv"
    edited = {}
    if sheet.exists():
        with sheet.open(newline="", encoding="utf-8") as f:
            edited = {r["dialogue_id"]: r for r in csv.DictReader(f)}
    table, text, failures = [], [], 0
    for r in rows:
        case = cases[r["instance_id"]]
        flags = [f"{m['id']}:{'+'.join(found)}" for m in r["messages"] if m["role"] == "user"
                 for found in [disclosure_flags(m["content"], case["persona"])] if found]
        row = {"dialogue_id": r["dialogue_id"], "persona_id": r["persona_id"], "scenario_id": r["scenario_id"],
               "disclosure_mode": r["disclosure_mode"], "stated_outright": "; ".join(flags)}
        try:
            review = judge_dialogue(r, case, slots, prompt, client, out / "reviews" / f"{r['dialogue_id']}.json")
            row.update({k: review[k] for k in SCORES}, **{k: "; ".join(review[k]) for k in LISTS},
                       judge_verdict=review["verdict"], judge_reason=review["reason"])
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            failures += 1
            row.update({k: "" for k in SCORES + LISTS}, judge_verdict="", judge_reason=f"JUDGE FAILED: {exc}")
        # verdict is what freeze reads. It starts as the judge's and keeps any manual change.
        old = edited.get(r["dialogue_id"], {})
        overruled = old.get("verdict", "") not in ("", old.get("judge_verdict", ""))
        row["verdict"] = old["verdict"] if overruled else row["judge_verdict"]
        row["notes"] = old.get("notes", "")
        table.append(row)
        text.append(f"## {r['dialogue_id']} · {r['persona_id']} · {r['scenario_id']}\n")
        text.extend(f"**{m['role']} ({m['id']}):** {m['content']}\n" for m in r["messages"])
    write_csv(sheet, table)
    (out / "review_transcripts.md").write_text("\n".join(text), encoding="utf-8")
    kept = sum(row["verdict"] == "keep" for row in table)
    print(f"Reviewed {len(table)} dialogue(s): {kept} keep, {failures} judge failure(s): {sheet}")
    return 1 if failures else 0
