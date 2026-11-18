#!/usr/bin/env python3
"""Generate Track 4 English report + editable presentation from local scoring outputs.

No LLM / network calls. Safe to rerun. Requires python-pptx only for .pptx export;
HTML, CSV, and Markdown reports use the Python standard library.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

KEYS = ('no_previous', 'with_previous', 'explicit_only', 'conservative')
NAMES = {
    'no_previous': 'No previous profile',
    'with_previous': 'With previous profile',
    'explicit_only': 'Explicit only',
    'conservative': 'Conservative prompt',
}
DATASET = Path('outputs/track4-realistic/dataset/dataset.jsonl')
OUT = Path('results/track4-realistic')
METRICS = Path('outputs/track4-realistic')
EXPECTED = 360
COLORS = {'no_previous': '#3969AC', 'with_previous': '#00A699',
          'explicit_only': '#A65E2E', 'conservative': '#8C65B9'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def f_pct(x):
    return f'{x*100:.2f}%' if isinstance(x, (int, float)) else '—'


def s(x):
    return html.escape(str(x))


def collect():
    entries = {}
    for name in KEYS:
        metrics = METRICS / name / 'scores/metrics.json'
        pmeta = METRICS / name / 'predictions.meta.json'
        if not metrics.exists() or not pmeta.exists():
            entries[name] = {'present': False, 'complete': False, 'predictions': 0, 'failures': None}
            continue
        m, pm = read_json(metrics), read_json(pmeta)
        predicted = pm.get('predictions', 0)
        failures = len(pm.get('failures', []))
        entries[name] = {'present': True, 'complete': predicted == EXPECTED and failures == 0,
                         'predictions': predicted, 'failures': failures,
                         'metrics': m, 'pm': pm, 'last': m.get('final_checkpoint', {})}
    return entries


def profile_persistence(name):
    path = METRICS / name / 'predictions.jsonl'
    if not path.exists():
        return None
    dialogues = defaultdict(dict)
    for raw in path.read_text(encoding='utf-8').splitlines():
        if raw.strip():
            row = json.loads(raw)
            dialogues[row['dialogue_id']][int(row['turn'])] = row['slots']
    changes, retained, added, removed = 0, 0, 0, 0
    for turns in dialogues.values():
        for t in range(2, 6):
            if t not in turns or t - 1 not in turns:
                continue
            a, b = turns[t-1], turns[t]
            for slot, old in a.items():
                ov, nv = old['value'], b[slot]['value']
                if ov is not None and nv is not None:
                    if ov == nv:
                        retained += 1
                    else:
                        changes += 1
                elif ov is None and nv is not None:
                    added += 1
                elif ov is not None and nv is None:
                    removed += 1
    return {'unchanged': retained, 'changed': changes, 'added': added, 'removed': removed,
            'old_known_stability': retained/(retained+changes+removed) if retained+changes+removed else None}


def chart_svg(entries, field, title, percent=True):
    W, H, left, maxw = 760, 270, 235, 435
    arr = []
    for name in KEYS:
        e = entries[name]
        val = e.get('last', {}).get(field) if e['present'] else None
        arr.append((name, val))
    vals = [v for _,v in arr if isinstance(v,(int,float))]
    hi = max([1 if percent else 1] + vals) if vals else 1
    rects = [f'<text x="{left}" y="25" font-size="19" font-weight="700" fill="#132c43">{s(title)}</text>']
    for i, (name, value) in enumerate(arr):
        y = 65 + i * 48
        rects.append(f'<text x="16" y="{y+18}" font-size="14" fill="#294055">{s(NAMES[name])}</text>')
        rects.append(f'<rect x="{left}" y="{y}" width="{maxw}" height="24" rx="5" fill="#edf1f5"/>')
        if value is not None:
            bar = maxw*value/hi if hi else 0
            rects.append(f'<rect x="{left}" y="{y}" width="{bar:.1f}" height="24" rx="5" fill="{COLORS[name]}"/>')
            label = f_pct(value) if percent else str(value)
            rects.append(f'<text x="{left+maxw+9}" y="{y+18}" font-size="14" fill="#182a39">{label}</text>')
        else:
            rects.append(f'<text x="{left+maxw+9}" y="{y+18}" font-size="14" fill="#5d6976">pending</text>')
    return f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{s(title)}">'+''.join(rects)+'</svg>'


def trend_svg(entries):
    W,H, lx,ry,top,by=830,340,65,790,60,270
    parts=['<text x="65" y="29" fill="#132c43" font-size="19" font-weight="700">Partial credit by dialogue turn</text>']
    for rate in (0,.05,.10,.15,.20):
        y=by-(rate/.2)*(by-top)
        parts += [f'<line x1="{lx}" x2="{ry}" y1="{y}" y2="{y}" stroke="#dfe5ec"/>',
                  f'<text x="10" y="{y+5}" fill="#667584" font-size="12">{rate*100:.0f}%</text>']
    for t in range(1,6):
        x=lx+(t-1)*(ry-lx)/4
        parts.append(f'<text x="{x-4:.1f}" y="{by+25}" fill="#667584" font-size="13">{t}</text>')
    for i,name in enumerate(KEYS):
        m=entries[name].get('metrics')
        if not m: continue
        by_turn=m.get('by_turn',{})
        vals=[by_turn.get(str(t),{}).get('mean_partial_credit') for t in range(1,6)]
        if any(v is None for v in vals): continue
        pts=' '.join(f'{lx+(t-1)*(ry-lx)/4:.2f},{by-(min(0.2,v)/.2)*(by-top):.2f}' for t,v in enumerate(vals,1))
        parts.append(f'<polyline fill="none" stroke="{COLORS[name]}" stroke-width="3" points="{pts}"/>')
        for t,v in enumerate(vals,1):
            x=lx+(t-1)*(ry-lx)/4;y=by-(min(.2,v)/.2)*(by-top)
            parts.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{COLORS[name]}"/>')
    for i,name in enumerate(KEYS):
        x=70+i*195
        parts += [f'<rect x="{x}" y="312" width="13" height="13" rx="3" fill="{COLORS[name]}"/>',
                  f'<text x="{x+18}" y="324" font-size="12" fill="#294055">{s(NAMES[name])}</text>']
    return f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Partial credit by turn">'+''.join(parts)+'</svg>'


def markdown_report(entries,meta):
    complete=all(e['complete'] for e in entries.values())
    sha=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    lines=[
        '# Track 4 – Profiler Strategy: Realistic Dataset Experiments',
        '', '**Study status:** '+('All four configured runs complete.' if complete else 'INCOMPLETE: some runs are missing or have failures.'),
        f'**Dataset:** 72 synthetic dialogues, 11 personas, 32 scenarios, 5 user turns each; source metadata status `{meta.get("status")}`, version `{meta.get("version")}`.',
        f'**Dataset SHA256:** `{sha}`.',
        '**Profiler model:** `gpt-4.1-mini` (same model across conditions).',
        '**Protocol:** 5 profiling checkpoints per dialogue; same fixed dialogue dataset and deterministic scoring.',
        '', '## Strategy definitions', '',
        '- **No previous profile:** `evidence_required`, no previous profile passed.',
        '- **With previous profile:** `evidence_required`, previous prediction passed as state.',
        '- **Explicit only:** only attributes explicitly stated by the user can be filled.',
        '- **Conservative prompt:** baseline policy, plus instructions to avoid unsupported inferences.',
        '', '## Final checkpoint metrics', '',
        '| Strategy | Completed checkpoints | Failures | Exact accuracy | Partial credit | Coverage | Wrong attributions |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name in KEYS:
        e=entries[name];r=e.get('last', {})
        lines.append(f'| {NAMES[name]} | {e["predictions"]}/{EXPECTED} | {e["failures"] if e["failures"] is not None else "—"} | {f_pct(r.get("exact_accuracy"))} | {f_pct(r.get("mean_partial_credit"))} | {f_pct(r.get("coverage"))} | {r.get("wrong_attributions", "—")} |')
    lines += ['', '## Profile changes between adjacent checkpoints', '',
              '| Strategy | Retained values | Changed known values | New values | Values removed |',
              '|---|---:|---:|---:|---:|']
    for name in KEYS:
        p=profile_persistence(name) or {}
        lines.append(f'| {NAMES[name]} | {p.get("unchanged","—")} | {p.get("changed","—")} | {p.get("added","—")} | {p.get("removed","—")} |')
    lines += ['', '## Findings and interpretation', '',
              '- Compare **partial credit and coverage together**: the highest credit score alone does not guarantee more useful predictions.',
              '- Wrong attributions are **strict non-exact matches**, not necessarily hallucinations; semantically reasonable answers may score 0.',
              '- A retained profile value can be correct or wrong. Retention alone does not prove that memory causes error persistence.',
              '- Results are exploratory until the team reviews/freezes this draft dataset and completes the updated evaluation.',
              '- Check failed checkpoints before comparing models: failed records are excluded from scoring.',
              '', '## Next steps before calling the study final', '',
              '1. Confirm the team accepts the dataset as frozen; preserve its exact fingerprint.',
              '2. Verify all 360 checkpoints per condition are valid; rerun failed checkpoints without changing config.',
              '3. Ask the evaluation team to apply their semantic/judge and human-check metrics.',
              '4. Repeat key strategies across additional stochastic runs before strong claims.',
              '5. Commit only small summaries and configs, not `.env` or `outputs/`.',
              '']
    return '\n'.join(lines)


def html_report(entries,meta):
    table=''.join('<tr><td>'+s(NAMES[n])+'</td><td>'+str(e['predictions'])+'/360</td><td>'+str(e['failures'])+'</td><td>'+f_pct(e.get('last',{}).get('mean_partial_credit'))+'</td><td>'+f_pct(e.get('last',{}).get('coverage'))+'</td><td>'+s(e.get('last',{}).get('wrong_attributions','—'))+'</td></tr>' for n,e in entries.items())
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Track 4 Profiler Strategy Results</title>
<style>body{{margin:0;background:#eef2f6;color:#13293b;font-family:Arial,Helvetica,sans-serif}}main{{max-width:1030px;margin:auto;padding:46px 25px}}section{{background:white;border-radius:16px;padding:30px;margin-bottom:18px;box-shadow:0 2px 12px #17324912}}h1{{font-size:32px;margin:0}}h2{{margin:0 0 14px}}.small{{font-size:14px;color:#52677b}}.pill{{background:#e8f1f0;color:#13645b;border-radius:30px;display:inline-block;padding:7px 12px;margin:14px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:11px;text-align:left;border-bottom:1px solid #e8edf1}}th{{background:#f5f8fb}}svg{{width:100%;height:auto}}p,li{{line-height:1.65}}</style></head><body><main>
<section><div class="small">CS546 · Track 4 · Preliminary research report</div><h1>Profiler Strategy Experiment</h1><div class="pill">Team dataset: {s(meta.get('status'))} · version {s(meta.get('version'))}</div><p>72 synthetic dialogues · 11 personas · 32 scenarios · 5 user turns each · GPT-4.1-mini</p><p class="small">This report contains observed local scores only. Missing conditions are marked pending. Raw run outputs are not included.</p></section>
<section><h2>Strategies and the research question</h2><p>Does reusing the previous profile improve inferred attributes? How do stricter policies change the trade-off between coverage and unsupported guesses?</p><p>No previous · With previous · Explicit only · Conservative prompting.</p></section>
<section><h2>Final-checkpoint overview</h2><table><thead><tr><th>Strategy</th><th>Checkpoints</th><th>Failures</th><th>Partial credit</th><th>Coverage</th><th>Non-exact attributions</th></tr></thead><tbody>{table}</tbody></table><p class="small">Expected 360 checkpoints per condition. This dataset is still marked DRAFT in metadata.</p></section>
<section><h2>Results at a glance</h2>{chart_svg(entries,'mean_partial_credit','Mean partial credit')}{chart_svg(entries,'coverage','Coverage')}</section>
<section><h2>Change over time</h2>{trend_svg(entries)}<p class="small">Scores are averaged across target attributes; earlier dialogue turns offer less evidence.</p></section>
<section><h2>Important limitations</h2><p>The current evaluator requires exact matches in many fields. Some predictions that are conceptually close to ground truth receive zero. A non-exact attribution is not necessarily a fabricated claim. A missing checkpoint is excluded, not counted as wrong.</p><p>Dialogue samples share synthetic personas and are correlated. Results remain provisional until team review/freeze, updated scoring and repeated runs.</p></section>
</main></body></html>'''


def pptx_report(entries,meta,output):
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
        from pptx.enum.shapes import MSO_SHAPE
    except ImportError:
        print('No python-pptx installed: skipping editable slides. Install with: python3.12 -m pip install python-pptx')
        return False
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    navy=RGBColor(16,39,62);teal=RGBColor(0,157,143);gray=RGBColor(92,111,126)
    def box(sl,x,y,w,h,fill=None):
        sh=sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill: sh.fill.solid();sh.fill.fore_color.rgb=fill
        else: sh.fill.background()
        sh.line.fill.background()
        return sh
    def text(sl,t,x,y,w,h,size=18,bold=False,color=navy):
        shape=sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf=shape.text_frame;tf.word_wrap=True
        for i,line in enumerate(t.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
        return shape
    def slide(title,kicker='CS546  /  TRACK 4'):
        sl=prs.slides.add_slide(prs.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=RGBColor(248,250,252)
        box(sl,0,0,13.333,.13,teal);text(sl,kicker,.6,.37,8,.4,11,True,teal);text(sl,title,.6,.90,12,0.8,30,True)
        text(sl,'Realistic-all-t5 • 72 dialogues • Draft dataset',.6,7.12,10,.22,10,False,gray)
        return sl
    sl=slide('Profiler Strategy Experiments', 'CS546 FINAL PROJECT  /  TRACK 4')
    text(sl,'A reproducible comparison of four inference strategies',.8,2.17,10,.6,24,False)
    box(sl,.8,3.35,11.7,2.0,RGBColor(230,243,242))
    text(sl,'72 dialogues  •  11 personas  •  32 scenarios  •  5 user turns',1.2,3.75,11,1,25,True,navy)
    text(sl,'Experiment outputs are provisional: the dataset metadata says DRAFT.',.8,5.9,11,.55,16,False,gray)
    sl=slide('Our question and strategy definitions')
    entries2=[('01  No previous profile','Each checkpoint infers from the transcript without previous predictions.'),
             ('02  With previous profile','Uses its previous predictions as state, not as new evidence.'),
             ('03  Explicit only','Only attributes directly stated by the user can be filled.'),
             ('04  Conservative prompt','Adds stricter instructions to avoid unsupported guesses.')]
    for i,(a,b) in enumerate(entries2):
        y=1.88+i*1.13; box(sl,.7,y,11.9,.95,RGBColor(234,241,246))
        text(sl,a,.97,y+.1,4.5,.35,17,True);text(sl,b,5.1,y+.11,7,.67,15)
    sl=slide('Experimental setup')
    text(sl,'Fixed inputs',.8,1.87,5,.5,21,True,teal)
    text(sl,'Same 72 conversations in every condition\nFive checkpoints: turns 1, 2, 3, 4, 5\nSame profiler model: GPT-4.1-mini\nExisting rule-based evaluation',.8,2.5,5.9,3.5,18)
    text(sl,'What varies',7,1.87,5,.5,21,True,teal)
    text(sl,'Previous-profile access\nInference policy\nConservative prompt instructions',7,2.5,5.3,2.8,18)
    text(sl,'The dataset has not yet been formally frozen.',.8,6.3,11,.5,16,True,gray)
    sl=slide('Final-checkpoint comparison')
    y=2.05
    for i,n in enumerate(KEYS):
        e=entries[n];r=e.get('last',{})
        text(sl,NAMES[n],.8,y+i*.92,3.4,.4,18,True)
        score=r.get('mean_partial_credit')
        barw=max(0.03,min(6.3,(score or 0)*50))
        box(sl,4.3,y+.1+i*.92,6.3,.31,RGBColor(229,235,240))
        if score is not None: box(sl,4.3,y+.1+i*.92,barw,.31,RGBColor(0,157,143))
        label=f'Partial {f_pct(score)}  |  Cov. {f_pct(r.get("coverage"))}' if score is not None else 'PENDING'
        text(sl,label,10.8,y+i*.92,2.5,.6,12)
    text(sl,'Compare coverage alongside partial credit; failures must be reported separately.',.8,6.32,11,.5,14,False,gray)
    sl=slide('How scores change over five turns')
    datasets=[]
    for n in KEYS:
        bm=entries[n].get('metrics',{}).get('by_turn',{})
        vals=[bm.get(str(t),{}).get('mean_partial_credit') for t in range(1,6)]
        if all(isinstance(v,(int,float)) for v in vals):datasets.append((n,vals))
    if datasets:
        x0,y0=1.0,5.8;plotw=10.8;ploth=3.5
        for i in range(5):
            x=x0+i*(plotw/4);text(sl,str(i+1),x,6.0,.4,.4,13,False,gray)
        maximum=max(.08,max(v for _,vs in datasets for v in vs)*1.2)
        from pptx.util import Pt as Pt2
        for n,vs in datasets:
            rgb=RGBColor.from_string(COLORS[n][1:]);coords=[]
            for i,val in enumerate(vs):
                x=x0+i*plotw/4; y=y0-min(1,val/maximum)*ploth
                coords.append((x,y));circle=sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(.12), Inches(.12));circle.fill.solid();circle.fill.fore_color.rgb=rgb;circle.line.fill.background()
            for a,b in zip(coords,coords[1:]):
                line=sl.shapes.add_connector(1, Inches(a[0]+.06), Inches(a[1]+.06), Inches(b[0]+.06), Inches(b[1]+.06));line.line.color.rgb=rgb;line.line.width=Pt2(3)
        for i,(n,_) in enumerate(datasets):
            text(sl,NAMES[n],1.0+(i%2)*5.9,1.9+(i//2)*.45,5.6,.35,14,True,RGBColor.from_string(COLORS[n][1:]))
    else:text(sl,'Trend data pending. Run the four conditions and regenerate this deck.',1,2.5,11,2,22)
    sl=slide('Profile stability and failure checks')
    for i,n in enumerate(KEYS):
        p=profile_persistence(n)
        msg=f'{NAMES[n]} — '
        if p:msg+=f'{p["unchanged"]} kept, {p["changed"]} revised, {p["added"]} added, {p["removed"]} removed'
        else:msg+='pending'
        text(sl,msg,.8,1.93+i*.95,11,.6,19)
    text(sl,'Repeated values are not automatically errors. Judge persistence against evidence and ground truth.',.8,6.27,11,.7,15,False,gray)
    sl=slide('Interpretation and next steps')
    text(sl,'What the current evaluation can tell us',.8,1.8,11,.6,21,True,teal)
    text(sl,'• Partial credit: how much of a target attribute is matched\n• Coverage: how often a value is attempted\n• Non-exact attributions: mismatches under a strict scoring rule\n• Profile stability: whether predicted values persist or change',.8,2.5,11,2.2,18)
    text(sl,'What remains before a final claim',.8,5.0,11,.5,21,True,teal)
    text(sl,'Team dataset freeze/review • updated semantic scoring • repeated model runs',.8,5.65,11,.8,16)
    prs.save(output)
    return True


def build_report():
    if not DATASET.exists():
        raise SystemExit(f'Missing {DATASET}: extract the package into the repository root first.')
    meta=read_json(DATASET.with_suffix('.meta.json'))
    entries=collect()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'summary.md').write_text(markdown_report(entries,meta),encoding='utf-8')
    (OUT/'report.html').write_text(html_report(entries,meta),encoding='utf-8')
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['strategy','expected_checkpoints','predictions','failures','run_complete','exact_accuracy','partial_credit','coverage','wrong_attributions','mean_list_precision','mean_list_recall'])
        for n in KEYS:
            e=entries[n];r=e.get('last',{})
            writer.writerow([n,EXPECTED,e['predictions'],e['failures'],e['complete'],r.get('exact_accuracy'),r.get('mean_partial_credit'),r.get('coverage'),r.get('wrong_attributions'),r.get('mean_list_precision'),r.get('mean_list_recall')])
    pptfile=OUT/'Track4_Presentation.pptx'
    pptx_report(entries,meta,pptfile)
    (OUT/'presentation_script.md').write_text('''# Track 4 – short presentation script (English)\n\n**Slide 1:** We compared four profiling strategies on 72 simulated dialogues from 11 personas, with five user turns each. The shared dataset is still marked as draft.\n\n**Slide 2:** We tested a baseline without previous profiles, one that receives the previous profile, an explicit-only policy, and a conservative version of the baseline.\n\n**Slide 3:** Every strategy used exactly the same dialogues, checkpoints, and profiler model. This helps isolate what changes when the strategy changes.\n\n**Slide 4:** Read the final-checkpoint table. Identify the best observed partial credit, but also compare coverage, failure count, and strict mismatches. Do not call any small differences statistically significant.\n\n**Slide 5:** The turn-by-turn chart shows whether the model improves as conversations progress.\n\n**Slide 6:** Profile stability measures whether earlier values are retained. It does not on its own prove that the previous profile caused wrong predictions.\n\n**Slide 7:** The next evaluation is to apply the team's frozen dataset and upgraded semantic/judge scoring and repeat stochastic runs.\n''',encoding='utf-8')
    print('Report generated in:', OUT)
    for p in sorted(OUT.iterdir()): print(' -',p)
    if not all(e['complete'] for e in entries.values()):
        print('IMPORTANT: Some strategies have missing or failed checkpoints; slides are preliminary.')
    if meta.get('status')!='frozen':
        print('IMPORTANT: Source metadata is DRAFT; do not present this as a frozen final benchmark.')


if __name__ == '__main__':
    build_report()
