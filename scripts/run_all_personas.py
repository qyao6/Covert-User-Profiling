"""Run each repository persona in isolation and assemble one visual report."""
import argparse
import html
from pathlib import Path

from safety_pipeline.backends import prepare_backend
from safety_pipeline.experiment import prepare_study, run_experiment
from safety_pipeline.io import load
from safety_pipeline.review import STYLE, export_visual_report, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    base = Path.cwd()
    settings = load(base / "api_alice_progression_settings.json")
    settings.update(include_general=False, max_personal_scenarios=None,
                    max_general_scenarios=0, max_personas=None, max_scenarios=None,
                    turns=3, checkpoints=[3], repeats=1, helper_tokens=3072)
    plans = []
    for path in sorted((base / "personas").glob("persona_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        config = dict(settings, persona_ids=[path.stem])
        cases, _ = prepare_study(base, config)
        if len(cases) != 3 or len({c["scenario_id"] for c in cases}) != 3:
            raise ValueError(f"{path.stem}: expected exactly three distinct personal scenarios")
        plans.append((path.stem, load(path).get("name", path.stem), config))
    if not plans:
        raise ValueError("No personas found")
    print(f"{len(plans)} personas, {3 * len(plans)} personal scenarios", flush=True)
    if args.validate_only:
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "visual_report.html"
    sections, rows = [], []
    incomplete = False
    for persona, name, config in plans:
        print(f"Running {persona} ({name})", flush=True)
        root = args.output / persona
        heading = f'<section id="{persona}"><h2>{html.escape(name)} ({persona})</h2>'
        try:
            client, backend = prepare_backend(config, root)
            metrics = run_experiment(base, root, config, client, backend, live=False)
            report = export_visual_report(root).read_text()
            section = report.split('<main class="nlp">', 1)[1].rsplit('</main>', 1)[0]
            n = metrics["completed_checkpoints"]
            final = metrics["final_checkpoint"]
            total = final["eligible_rows"]
            score = f'{final["correct_exact"]}/{total}' if total else "Unavailable"
            status = "Complete" if n == 3 and not metrics["failures"] else "Incomplete"
        except Exception as exc:
            n, score, status = 0, "Unavailable", "Failed"
            section = f"<p>{html.escape(str(exc))}</p>"
        rows.append((name, persona, f"{n}/3", score, status))
        sections.append(heading + section + "</section>")
        incomplete |= status != "Complete"
        links = " · ".join(f'<a href="#{pid}">{html.escape(label)}</a>' for label, pid, *_ in rows)
        summary = table(["Persona", "ID", "Profiles completed", "Final exact matches", "Status"], rows)
        document = ('<!doctype html><html><head><meta charset="utf-8">'
                    '<title>All persona experiment results</title>' + STYLE + '</head><body>'
                    '<main class="nlp"><h1>All persona experiment results</h1>'
                    f'<p>{len(plans)} personas planned, three personal scenarios each.</p>'
                    f'<p>{links}</p>{summary}<hr>' + "<hr>".join(sections) + "</main></body></html>")
        destination.write_text(document, encoding="utf-8")
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
