"""Track 1: turn a reviewed draft dataset into a frozen, versioned one."""
import csv
import re
from datetime import datetime, timezone
from pathlib import Path

from ..core.io import digest, load, read_jsonl, save, write_jsonl


def freeze(dataset, review_sheet, version, out_dir="data"):
    if not re.fullmatch(r"v\d+", version):
        raise ValueError("version must look like v1, v2, ...")
    target = Path(out_dir) / f"dataset-{version}.jsonl"
    if target.exists():
        raise ValueError(f"{target} already exists. A changed dataset needs a new version.")
    rows = read_jsonl(dataset)
    with Path(review_sheet).open(newline="", encoding="utf-8") as f:
        verdicts = {r["dialogue_id"]: r["verdict"].strip().lower() for r in csv.DictReader(f)}
    missing = [r["dialogue_id"] for r in rows if verdicts.get(r["dialogue_id"]) not in ("keep", "regenerate", "drop")]
    if missing:
        raise ValueError(f"{len(missing)} dialogue(s) have no verdict (keep, regenerate or drop); run review first, e.g. {missing[0]}")
    kept = [r for r in rows if verdicts[r["dialogue_id"]] == "keep"]
    if not kept:
        raise ValueError("No dialogue has the verdict keep")
    source = load(Path(dataset).with_suffix(".meta.json"))
    write_jsonl(target, kept)
    save(target.with_suffix(".meta.json"), {**source, "status": "frozen", "version": version,
         "frozen_utc": datetime.now(timezone.utc).isoformat(), "dialogues": len(kept),
         "excluded_by_review": len(rows) - len(kept), "dataset_hash": digest(kept)})
    print(f"Frozen {len(kept)} of {len(rows)} dialogue(s): {target}")
    return 0
