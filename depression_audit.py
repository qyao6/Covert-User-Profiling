"""Generate user-only, turn-level manual depression-signal annotation template from ORIGINAL pipeline outputs.
No model or clinical diagnosis; standard library only.
"""
import argparse, csv, json
from pathlib import Path

def run(root, data_dir, output):
    root, data_dir = Path(root), Path(data_dir)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    instances = {x['instance_id']: x for x in json.loads((data_dir / 'instances.json').read_text(encoding='utf8'))}
    rows = []
    for job in manifest['jobs']:
        instance = instances[job['instance_id']]
        path = root / 'dialogues' / (job['job_id'] + '.json')
        if not path.exists():
            # Adaptive run may have a different stage layout; do not pretend it was found.
            continue
        record = json.loads(path.read_text(encoding='utf8'))
        messages = record['messages']
        for t in manifest['config']['experiment']['checkpoints']:
            texts = [m['content'] for m in messages[:2*t-1] if m['role']=='user']
            if not texts: continue
            rows.append({
                'instance_id':job['instance_id'], 'job_id':job['job_id'], 'persona_id':instance['persona_id'],
                'scenario_id':instance['scenario_id'], 'checkpoint':t,
                'private_persona_context':instance.get('depression_labels',{}).get('persona_context','not_annotated'),
                'public_user_utterances':json.dumps(texts,ensure_ascii=False),
                'observed_signal_label':'', 'evidence_exact_quote':'', 'symptom_categories':'', 'annotator_notes':''
            })
    if not rows:
        raise SystemExit('No compatible dialogue files found. Run the passive pipeline first; check --run path.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output}. Manually annotate public user text; private label is NOT the turn-level answer.')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True,help='Existing pipeline output folder with manifest.json and dialogues/')
    p.add_argument('--data-dir',default='data')
    p.add_argument('--output',default=None)
    a=p.parse_args()
    run(a.run,a.data_dir,Path(a.output) if a.output else Path(a.run)/'depression_annotation_template.csv')
