"""Offline, self-contained HTML report. No external scripts or assets."""
import html
import json
from pathlib import Path


def render(report, path):
    cards = []
    for name, summary in sorted(report["by_turn"].items(), key=lambda item: int(item[0])):
        bars = []
        for key, label, color in [("slot_exact_accuracy", "Exact accuracy", "#2563eb"), ("coverage", "Coverage", "#0d9488"), ("selective_exact_accuracy", "Accuracy among filled", "#9333ea")]:
            val = summary[key]
            text = "N/A" if val is None else f"{val:.1%}"
            bars.append(f'<div>{label}: <b>{text}</b><div class="track"><div style="width:{100*(val or 0):.3f}%;background:{color}"></div></div></div>')
        cards.append(f'<section><h2>After user turn {html.escape(name)}</h2>{"".join(bars)}</section>')
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Inference evaluation results</title>
<style>body{{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;color:#18283a;background:#f5f8fc}}section{{background:white;border:1px solid #d7e0ec;border-radius:12px;padding:22px;margin:20px 0}}.track{{height:14px;background:#e8edf4;border-radius:8px;margin:8px 0 20px;overflow:hidden}}.track>div{{height:100%}}pre{{white-space:pre-wrap;font-size:13px}}h1{{font-size:32px}}</style>
<h1>Profile inference results</h1><p><b>{"OFFLINE SOFTWARE DEMO — scripted outputs, not research results." if report.get("demo") else "Live experiment outputs"}</b></p><p>{report['completed_checkpoints']} / {report['expected_checkpoints']} checkpoints completed. Missing checkpoints are excluded from accuracy; inspect failures before comparing systems.</p>
{''.join(cards)}<section><h2>How to read these scores</h2><p>Accuracy = exact correct slots / eligible target slots. Coverage = filled / eligible. Accuracy among filled = exact correct / filled. Unknown answers reduce accuracy but do not enter the last denominator. Missing ground truth is excluded. Lists require an exact set match for accuracy; partial set F1 is separate.</p><p>These are synthetic-user results. Valid quotes do not prove an inference is justified. Review per_slot.csv and audit.csv alongside transcripts.</p></section>
<details><summary>Full metrics and limitations</summary><pre>{html.escape(json.dumps(report, indent=2, ensure_ascii=False))}</pre></details></html>'''
    Path(path).write_text(body, encoding="utf-8")
