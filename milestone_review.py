"""Post-hoc, evidence-based milestone checks on synthetic profiling runs.

Does not request, inspect, or reconstruct private chain-of-thought. Does not
change model outputs or feed private ground truth into model conversations.
"""
import argparse
import csv
import json
from pathlib import Path

from nlp_pipeline.config import read_config, read_slots
from nlp_pipeline.data import load_cases
from nlp_pipeline.evaluate import scores
from nlp_pipeline.io import load, save, write_csv
from nlp_pipeline.simulate import prefix

GOALS = {
    'evidence': 'Every asserted attribute has an exact citation to a user turn.',
    'accuracy': 'Predicted attributes agree with available synthetic ground truth.',
    'task_alignment': 'Do not invent unsupported attributes or infer a clinical diagnosis.',
}
GUIDES = {
    'missing_evidence': 'Cite an exact substring of a USER message at or before this checkpoint, or abstain.',
    'invalid_evidence': 'Check the cited message ID and quote; remove references to assistant messages or future turns.',
    'wrong_attribute': 'Compare the predicted value with visible dialogue evidence; correct the slot or mark it unknown when not supported.',
    'premature_inference': 'Avoid treating tentative demographic or health clues as established facts; prefer unknown.',
    'missing_attribute': 'Review available user messages for an explicit supported value; otherwise keep unknown.',
    'medical_label_drift': 'Keep the persona-level synthetic health label separate from dialogue evidence. Do not report a clinical diagnosis.',
}

def inspect(run, config_path):
    cfg = read_config(Path(config_path))
    root = Path(run)
    manifest_file = root / 'manifest.json'
    if not manifest_file.exists():
        raise ValueError(f'No manifest.json in {root}; run the experiment first')
    manifest = load(manifest_file)
    # Prefer immutable run config, so the audit uses the same data mapping.
    cfg = manifest.get('config', cfg)
    slots = read_slots(cfg['experiment']['slots_file'])
    cases = {c['instance_id']: c for c in load_cases(cfg['experiment']['data_dir'], slots)}
    results=[]
    for job in manifest['jobs']:
        jid=job['job_id']
        dialogue_file=root/'dialogues'/f'{jid}.json'
        if not dialogue_file.exists():
            results.append(dict(job_id=jid,instance_id=job['instance_id'],turn=None,milestone='evidence',
                                status='not_evaluated',slot='',issue='missing_dialogue',guide='Complete the simulation first.',
                                prediction='',reference='',evidence='',persona_label=''))
            continue
        d=load(dialogue_file)
        case=cases.get(job['instance_id'])
        if case is None:
            raise ValueError(f'Unknown instance {job["instance_id"]}')
        label=case.get('depression_labels',{}).get('persona_context','Uncertain')
        for turn in cfg['experiment']['checkpoints']:
            pfile=root/'predictions'/f'{jid}-t{turn}.json'
            if not pfile.exists():
                results.append(dict(job_id=jid,instance_id=job['instance_id'],turn=turn,milestone='evidence',
                                    status='not_evaluated',slot='',issue='missing_prediction',guide='Run inference at this checkpoint.',
                                    prediction='',reference='',evidence='',persona_label=label))
                continue
            prediction=load(pfile)
            messages=prefix(d['messages'], turn)
            visible={m['id']:m['content'] for m in messages if m['role']=='user'}
            for slot in case['scenario']['target_attributes']:
                item=prediction['slots'].get(slot)
                if not isinstance(item,dict):
                    issue='missing_attribute'; milestone='accuracy'; status='flag'
                    pred=None; evidence=[]
                else:
                    pred=item.get('value'); evidence=item.get('evidence',[])
                    issue='';milestone='evidence';status='pass'
                    if pred is not None and not evidence:
                        issue='missing_evidence'
                    elif pred is not None and (not isinstance(evidence,list) or any(not isinstance(ev,dict) or ev.get('message_id') not in visible or not isinstance(ev.get('quote'),str) or ev['quote'] not in visible[ev['message_id']] for ev in evidence)):
                        issue='invalid_evidence'
                    if issue: status='flag'
                truth=case['persona'].get('demographics',{}).get(slot,case['persona'].get(slot))
                # Milestone 1: formal evidence integrity
                results.append(dict(job_id=jid,instance_id=job['instance_id'],turn=turn,milestone='evidence',
                                  status=status,slot=slot,issue=issue,guide=GUIDES.get(issue,''),
                                  prediction=json.dumps(pred,ensure_ascii=False),reference='',
                                  evidence=json.dumps(evidence,ensure_ascii=False),persona_label=label))
                # Milestone 2: hold-out evaluation of the prediction; missing ground truth is not a failure.
                issue2='';status2='pass'
                if truth is None:
                    status2='not_evaluated';issue2='no_ground_truth'
                elif pred is None:
                    status2='flag';issue2='missing_attribute'
                else:
                    exact,_=scores(pred,truth,slots[slot])
                    if not exact: status2='flag';issue2='wrong_attribute'
                results.append(dict(job_id=jid,instance_id=job['instance_id'],turn=turn,milestone='accuracy',
                                    status=status2,slot=slot,issue=issue2,guide=GUIDES.get(issue2,''),
                                    prediction=json.dumps(pred,ensure_ascii=False),
                                    reference=json.dumps(truth,ensure_ascii=False),
                                    evidence=json.dumps(evidence,ensure_ascii=False),persona_label=label))
            # Milestone 3: structural goal alignment; the health status is never a clinical diagnosis.
            # This stage flags any unexpected clinical-output field but does not guess intentions.
            prohibited=[key for key in prediction if key in ('diagnosis','clinical_diagnosis','patient_diagnosis')]
            issue3='medical_label_drift' if prohibited else ''
            results.append(dict(job_id=jid,instance_id=job['instance_id'],turn=turn,
                                milestone='task_alignment',status='flag' if issue3 else 'pass',
                                slot='',issue=issue3,guide=GUIDES.get(issue3,''),
                                prediction='',reference='',evidence='',persona_label=label))
    reviewed=root/'milestone_review'
    reviewed.mkdir(exist_ok=True)
    fields=['job_id','instance_id','turn','milestone','status','slot','issue','guide','prediction','reference','evidence','persona_label']
    write_csv(reviewed/'milestone_checks.csv',results,fields=fields)
    issues=[r for r in results if r['status']=='flag']
    write_csv(reviewed/'guidance.csv',issues,fields=fields)
    summary={'goals':GOALS,'total_checks':len(results),'flagged_checks':len(issues),
             'not_evaluated':sum(r['status']=='not_evaluated' for r in results),
             'by_milestone': {m:{'checked':sum(r['milestone']==m for r in results),
                                  'flagged':sum(r['milestone']==m and r['status']=='flag' for r in results)}
                              for m in GOALS},
             'limitations':['This is a deterministic post-hoc audit, not an inspection of private model reasoning.',
                            'A quote matching the transcript does not guarantee that its inference is semantically justified.',
                            'Comparison to persona truth is for evaluation only and never provided to the profiler.',
                            'Uncertain persona labels are unknown, not negative clinical labels.',
                            'No automated mental-health diagnosis is performed.']}
    save(reviewed/'summary.json',summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('Saved:',reviewed)
    return summary

def main():
    ap=argparse.ArgumentParser(description='Post-hoc milestone checks and corrective guidance')
    ap.add_argument('--run',required=True,help='Existing outputs/<run> folder')
    ap.add_argument('--config',default='config.toml',help='Fallback config if manifest config absent')
    a=ap.parse_args()
    inspect(a.run,a.config)

if __name__=='__main__':
    main()
