"""Orchestration, immutable experiment manifest, restartable stage files."""
import contextlib
import os
from datetime import datetime, timezone
from pathlib import Path
from . import __version__
from .client import ChatClient
from .config import prompts, read_slots
from .data import load_cases
from .evaluate import aggregate, score_checkpoint
from .infer import infer_checkpoint, validate_prediction
from .io import digest, load, save, write_csv
from .report import render
from .simulate import simulate, prefix, validate_transcript


@contextlib.contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".running.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError(f"Run directory is locked: {path}. If no process is running, remove the stale lock.") from None
    os.close(fd)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def code_hash():
    root = Path(__file__).parent
    return digest({p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py"))})


def execute(cfg, stage="run", client=None, supplied_cases=None, demo=False):
    root = Path(cfg["experiment"]["output_dir"])
    with lock(root):
        return _execute(cfg, root, stage, client, supplied_cases, demo)


def _execute(cfg, root, stage, client, supplied_cases, demo):
    e = cfg["experiment"]
    slots, prompt = read_slots(e["slots_file"]), prompts(cfg)
    manifest_path = root / "manifest.json"
    fingerprint = digest({"config": cfg, "slots": slots, "prompts": prompt, "code": code_hash(), "demo": demo})
    cases = None
    if stage != "infer":
        cases = supplied_cases if supplied_cases is not None else load_cases(e["data_dir"], slots)
    if manifest_path.exists():
        manifest = load(manifest_path)
        if manifest["fingerprint"] != fingerprint:
            raise ValueError("Config, schema, prompts or code changed. Use a NEW output_dir; do not mix experiments.")
        if cases is not None and manifest["dataset_hash"] != digest(cases):
            raise ValueError("Dataset changed. Use a new output_dir.")
    else:
        if stage in ("infer", "evaluate"):
            raise ValueError("No run manifest; run simulate or run first")
        jobs = [{"job_id": digest([c["instance_id"], rep])[:24], "instance_id": c["instance_id"], "persona_id": c["persona_id"], "repeat": rep}
                for c in cases for rep in range(1, e["repeats"]+1)]
        manifest = {"version": __version__, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "fingerprint": fingerprint, "dataset_hash": digest(cases), "code_hash": code_hash(),
                    "config": cfg, "slots": slots, "prompts": prompt, "jobs": jobs, "demo": demo}
        save(manifest_path, manifest)
    client = client or ChatClient(cfg["model"], root / "calls")
    by_id = {c["instance_id"]: c for c in cases} if cases is not None else {}
    if e.get("mode", "adaptive") == "adaptive":
        from .adaptive import run_jobs
        return run_jobs(cfg, root, stage, client, by_id, manifest, slots, prompt, demo)
    failures, rows, completed = [], [], 0
    for job in manifest["jobs"]:
        jid = job["job_id"]
        dialogue_path = root / "dialogues" / f"{jid}.json"
        try:
            if stage in ("run", "simulate"):
                dialogue = simulate(by_id[job["instance_id"]], e["turns"], client, prompt, jid, dialogue_path)
            else:
                dialogue = load(dialogue_path)
            validate_transcript(dialogue["messages"], e["turns"])
            if dialogue["job_id"] != jid or dialogue["transcript_hash"] != digest(dialogue["messages"]):
                raise ValueError("Dialogue identity/hash mismatch")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            failures.append({"job_id": jid, "stage": "simulate" if stage in ("run", "simulate") else "load_dialogue", "error": str(exc)})
            continue
        if stage == "simulate":
            print(f"Saved dialogue: {job['instance_id']} repeat {job['repeat']}")
            continue
        for turn in e["checkpoints"]:
            path = root / "predictions" / f"{jid}-t{turn}.json"
            try:
                if stage in ("run", "infer"):
                    prediction = infer_checkpoint(dialogue, turn, slots, client, prompt["profiler"], cfg["inference"]["validation_retries"], path)
                else:
                    prediction = load(path)
                    if prediction["job_id"] != jid or prediction["turn"] != turn or prediction["prefix_hash"] != digest(prefix(dialogue["messages"], turn)):
                        raise ValueError("Prediction checkpoint identity/hash mismatch")
                    validate_prediction({"slots": prediction["slots"]}, slots, prefix(dialogue["messages"], turn))
                completed += 1
                if stage in ("run", "evaluate"):
                    rows.extend(score_checkpoint(by_id[job["instance_id"]], prediction, slots, job["repeat"]))
                print(f"Completed: {job['instance_id']} repeat {job['repeat']} turn {turn}")
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                failures.append({"job_id": jid, "turn": turn, "stage": stage, "error": str(exc)})
    save(root / f"{stage}_failures.json", failures)
    if stage in ("run", "evaluate"):
        expected = len(manifest["jobs"]) * len(e["checkpoints"])
        report = aggregate(rows, expected, completed, failures, e["turns"])
        report["demo"] = demo
        report["validation_repairs"] = sum(max(0, load(p).get("validation_attempts", 1)-1) for p in (root / "predictions").glob("*.json"))
        report["usage"] = usage(root)
        save(root / "metrics.json", report)
        write_csv(root / "per_slot.csv", rows, fields=list(rows[0]) if rows else ["job_id", "turn", "slot"])
        # Never overwrite human annotations when resuming/re-evaluating.
        write_csv(root / "audit_template.csv", rows, fields=list(rows[0]) if rows else ["job_id", "turn", "slot"])
        audit_path = root / "audit.csv"
        if not audit_path.exists():
            write_csv(audit_path, rows, fields=list(rows[0]) if rows else ["job_id", "turn", "slot"])
        render(report, root / "report.html")
    print(f"Stage {stage}: {len(failures)} failure(s). Outputs: {root}")
    return 1 if failures else 0


def usage(root):
    records = [load(p) for p in (root / "calls").glob("*.json")]
    totals = {"cached_responses": len(records), "prompt_tokens": 0, "completion_tokens": 0}
    for r in records:
        for key in ("prompt_tokens", "completion_tokens"):
            totals[key] += (r.get("usage") or {}).get(key, 0) or 0
    totals["note"] = "Provider-reported usage for saved successful responses, including repair calls. Failed/network-retried requests may also incur usage not recorded here."
    return totals
