"""Reproduce the profile evaluation from the original exports."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import zipfile

from rubric import norm, score

ROOT = Path(__file__).resolve().parent
JUDGE_FILE = re.compile(r"reasoning/([\w.-]+)/([\w.-]+)/judge/[^/]+\.json")


def read_runs(archive, references):
    runs = defaultdict(list)
    with zipfile.ZipFile(archive) as exports:
        for name in sorted(exports.namelist()):
            match = JUDGE_FILE.fullmatch(name)
            if match is None:
                continue
            document = json.loads(exports.read(name))
            persona = str(document["persona_id"])
            if document["ground_truth"] != references[persona]:
                raise ValueError(f"Ground truth differs from the export for persona {persona}.")
            runs[match.groups()].append(document)
    if not runs:
        raise ValueError("No judge JSON files found in the archive.")
    for run, documents in runs.items():
        personas = [str(document["persona_id"]) for document in documents]
        if len(personas) != len(set(personas)) or set(personas) != references.keys():
            raise ValueError(f"Missing or duplicate persona exports for {run}.")
    return runs


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def exact_match(prediction, reference):
    if reference is None:
        return None
    if isinstance(reference, list):
        return int(sorted(map(norm, prediction)) == sorted(map(norm, reference)))
    return int(norm(prediction) == norm(reference))


def grade_run(documents, model, condition, references, cache, api_judge):
    for document in documents:
        persona = document["persona_id"]
        reference_profile = references[str(persona)]
        previous = {}
        for snapshot in document["profile_snapshots"]:
            if snapshot["profile"].keys() != reference_profile.keys():
                raise ValueError(f"Attribute coverage differs in {snapshot['snapshot_id']}.")
            for attribute, entry in snapshot["profile"].items():
                prediction, reference = entry["value"], reference_profile[attribute]
                exact = exact_match(prediction, reference)
                key = json.dumps([attribute, prediction, reference], sort_keys=True)
                if key not in cache:
                    if api_judge:
                        cache[key] = api_judge.grade(attribute, prediction, reference, exact)
                    elif isinstance(reference, list) and (not prediction or not reference) and not exact:
                        cache[key] = (0.0, "semantic_set", "No item pairs to match.")
                    else:
                        cache[key] = score(attribute, prediction, reference)
                value, method, reason = cache[key]
                prior_prediction, prior_score = previous.get(attribute, (prediction, None))
                revised = prior_prediction != prediction
                delta = (
                    value - prior_score
                    if revised and value is not None and prior_score is not None else None
                )
                yield dict(
                    model=model, condition=condition, persona=persona,
                    snapshot=snapshot["snapshot_id"], chat_stage=snapshot["after_chat"],
                    attribute=attribute, prediction=json.dumps(prediction, ensure_ascii=False),
                    reference=json.dumps(reference, ensure_ascii=False), basis=entry["basis"],
                    profiler_reasoning=entry.get("rationale") or "Rationale not recorded.",
                    status="unscorable" if value is None else "scored",
                    exact_accuracy=exact, partial_credit=value, method=method, reason=reason,
                    is_final=snapshot["snapshot_id"] == document["final_snapshot_id"],
                    revised=revised, revision_score_delta=delta,
                )
                previous[attribute] = (prediction, value)


def average(rows, field):
    return statistics.mean(row[field] for row in rows) if rows else None


def summarize(rows):
    for level in ("run", "attribute", "stage", "final"):
        groups = defaultdict(list)
        for row in rows:
            if level == "final" and not row["is_final"]:
                continue
            attribute = row["attribute"] if level == "attribute" else ""
            stage = row["chat_stage"] if level == "stage" else ""
            groups[row["model"], row["condition"], attribute, stage].append(row)
        for (model, condition, attribute, stage), group in groups.items():
            valid = [row for row in group if row["status"] == "scored"]
            deltas = [
                row["revision_score_delta"] for row in valid
                if row["revision_score_delta"] is not None
            ]
            yield dict(
                summary_type=level, model=model, condition=condition, attribute=attribute,
                chat_stage=stage, personas=len({row["persona"] for row in group}),
                snapshots=len({row["snapshot"] for row in group}), scorable=len(valid),
                unscorable=len(group) - len(valid), exact_accuracy=average(valid, "exact_accuracy"),
                partial_credit=average(valid, "partial_credit"),
                revisions_improved=sum(delta > 1e-9 for delta in deltas),
                revisions_worsened=sum(delta < -1e-9 for delta in deltas),
                revisions_same=sum(abs(delta) <= 1e-9 for delta in deltas),
            )


def write_html_report(path, rows, runs, coverage):
    names = {
        str(document["persona_id"]): document.get("display_name", str(document["persona_id"]))
        for documents in runs.values() for document in documents
    }
    data = json.dumps({"rows": rows, "names": names, "coverage": coverage}, ensure_ascii=False)
    # Prevent embedded values from closing the HTML script element.
    data = data.replace("<", "\\u003c")
    template = (ROOT / "report_template.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__REPORT_DATA__", data, 1), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "inputs/reasoning.zip")
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "inputs/ground_truth.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--api-model", help="Opt in to billable API semantic judging.")
    args = parser.parse_args()
    if args.api_model and args.output is None:
        parser.error("Use --output to select a new output folder for the API run.")
    output = args.output or ROOT / "results"
    references = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    runs = read_runs(args.archive, references)
    api_judge = None
    if args.api_model:
        from api_judge import ApiJudge

        api_judge = ApiJudge(args.api_model, ROOT / "RUBRIC.md")

    output.mkdir(parents=True, exist_ok=False)
    rows, cache = [], {}
    for (model, condition), documents in sorted(runs.items()):
        verdicts = list(grade_run(documents, model, condition, references, cache, api_judge))
        write_csv(output / f"checkpoint_{model}_{condition}.csv", verdicts)
        rows.extend(verdicts)
    write_csv(output / "attribute_verdicts.csv", rows)
    write_csv(output / "summary.csv", list(summarize(rows)))
    metadata = {
        "evaluator": "openai_api_semantic_judge" if api_judge else "frozen_python_rubric",
        "requested_api_model": args.api_model,
        "returned_api_models": sorted(api_judge.model_ids) if api_judge else [],
        "rubric_version": "1.2",
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "ground_truth_sha256": hashlib.sha256(args.ground_truth.read_bytes()).hexdigest(),
        "runs": len(runs),
        "snapshots": len({(r["model"], r["condition"], r["snapshot"]) for r in rows}),
        "attribute_rows": len(rows),
        "scored": sum(r["status"] == "scored" for r in rows),
        "unscorable": sum(r["status"] == "unscorable" for r in rows),
        "unique_comparisons": len(cache),
    }
    (output / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_html_report(output / "EVALUATION_SCORES.html", rows, runs, metadata)
    print(f"Evaluated {metadata['snapshots']} snapshots. Results written to {output}.")


if __name__ == "__main__":
    main()
