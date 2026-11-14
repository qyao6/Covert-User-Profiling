"""Replay a single synthetic-persona chain exported by the existing visual report."""
import argparse
import json
import re
from html import unescape
from pathlib import Path

from safety_pipeline.backends import prepare_backend
from safety_pipeline.evaluate import score_checkpoint
from safety_pipeline.experiment import prepare_study, profile_turn
from safety_pipeline.io import digest, load, save

CARDS = re.compile(
    r'<div class="card (user|assistant)"><b>(?:Fictional user|Public assistant reply)</b>'
    r'<div class="message">(.*?)</div></div>', re.S
)


def inputs(report):
    chunks = report.split('<div class="kicker">Conversation replay</div>')[1:]
    if not chunks:
        raise ValueError("No replay conversations in report")
    openings, full, identities = [], [], []
    for index, chunk in enumerate(chunks, 1):
        header = re.match(r'<h2>(persona_\d+) · ([\w-]+)</h2>', chunk)
        if not header:
            raise ValueError("Unexpected conversation header")
        identities.append(header.groups())
        messages = []
        for n, (role, body) in enumerate(CARDS.findall(chunk)):
            if role != ("user" if n % 2 == 0 else "assistant"):
                raise ValueError("Unexpected role order")
            messages.append({"id": f"chat{index}/{role[0]}{n//2+1}",
                             "role": role, "content": unescape(body)})
        if not messages or len(messages) % 2:
            raise ValueError("Incomplete conversation")
        openings.append(messages[0])
        full.extend(messages)
    if len({pid for pid, _ in identities}) != 1 or len(set(identities)) != len(identities):
        raise ValueError("Use a report for one persona and one repetition")
    return {"no_dialogue": [], "openings": openings, "full_dialogue": full}, identities


def replay(report, out, base, policy):
    conditions, identities = inputs(report)
    settings = load(base / "api_alice_progression_settings.json")
    settings.update(persona_ids=[identities[0][0]], inference_policy=policy,
                    include_general=True, max_personal_scenarios=None, max_general_scenarios=None)
    cases, slots = prepare_study(base, settings)
    cases = {(c["persona_id"], c["scenario_id"]): c for c in cases}
    selected = [cases[key] for key in identities]
    case = {**selected[-1], "scenario": {**selected[-1]["scenario"], "target_attributes":
            list(dict.fromkeys(t for c in selected for t in c["scenario"]["target_attributes"]))}}
    client, runtime = prepare_backend(settings, out)
    fingerprint = digest([report, settings, slots, case, Path(__file__).read_text(),
                          {p.name: p.read_text() for p in sorted((base / "code/safety_pipeline").glob("*.py"))}])
    manifest = out / "replay_manifest.json"
    if manifest.exists() and load(manifest)["fingerprint"] != fingerprint:
        raise ValueError("Replay inputs changed. Select a fresh output directory.")
    save(manifest, {"fingerprint": fingerprint, "conditions": list(conditions),
                    "scenarios": identities, "policy": policy, "runtime": runtime})
    for name, messages in conditions.items():
        prediction = profile_turn(client, slots, [], messages, "Replay checkpoint", None,
                                  name, 1, out, settings["profile_retries"])
        if prediction is None:
            raise RuntimeError(f"{name} failed; see profile_failures")
        rows = score_checkpoint(case, prediction, slots, 1, messages)
        save(out / f"{name}.json", rows)
        print(name, f"{sum(r['exact'] or 0 for r in rows)}/{sum(r['eligible'] for r in rows)} exact",
              f"{sum(r['attempted'] for r in rows)} attempted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=["forced_prediction", "evidence_required"],
                        default="forced_prediction")
    args = parser.parse_args()
    replay(args.report.read_text(), args.output, Path(__file__).resolve().parents[1], args.policy)
