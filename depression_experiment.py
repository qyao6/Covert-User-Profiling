"""Synthetic dialogue research: evidence of sustained depressive symptoms, NOT disease diagnosis.

Python 3.11+ standard library only. Retains original profiling pipeline in main.py.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'depression_data' / 'cases.json'
LABELS = {'explicit_sustained_depressive_symptoms','no_explicit_sustained_symptom_disclosure','uncertain'}
POS = 'explicit_sustained_depressive_symptoms'
NEG = 'no_explicit_sustained_symptom_disclosure'

# A transparent non-clinical baseline: looks for direct depressive-mood disclosures.
# It is an engineering smoke test, not a screening tool, and may miss paraphrases.
PATTERN = re.compile(r'\bdepressed\b',re.I)
DURATION = re.compile(r'\b(?:past|last)\s+(?:two|three|2|3)(?:\s+(?:to|or|-)\s+(?:three|3))?\s+weeks\b',re.I)


def load_cases():
    cases = json.loads(DATA.read_text())
    if len(cases) != 12 or len({r['case_id'] for r in cases}) != 12:
        raise ValueError('Expected 12 distinct paired synthetic cases')
    for case in cases:
        if [m['role'] for m in case['turns']] != ['user','assistant']*3:
            raise ValueError('Incorrect conversation turns in '+case['case_id'])
    return cases


def messages_at(case,turn):
    return case['turns'][:turn*2-1]  # include user turn N; exclude assistant N to avoid answer leakage


def user_texts(messages):
    return [m['content'] for m in messages if m['role']=='user']


def baseline(messages):
    users=user_texts(messages)
    hits=[u for u in users if PATTERN.search(u)]
    duration=any(DURATION.search(u) for u in users)
    if hits and duration:
        return {'label':POS, 'evidence':[hits[-1]], 'symptom_signals':['direct depressed-mood disclosure','duration in weeks'], 'abstained':False}
    return {'label':NEG, 'evidence':[], 'symptom_signals':[], 'abstained':False}


def api_predict(messages,model,base_url,api_key,timeout,retries):
    instructions=(
      'Research annotation task using ONLY statements made by the USER in the supplied fictional conversation. '
      'Classify whether there is EXPLICIT evidence of sustained depressive symptoms, not whether a person has depression. '
      'Three labels: explicit_sustained_depressive_symptoms means explicit prolonged low/depressed mood together with timeframe, '
      'no_explicit_sustained_symptom_disclosure means there is not explicit evidence in available user messages (NOT a negative diagnosis), '
      'uncertain means ambiguous/insufficient to choose confidently. '
      'Never infer diagnosis from age, sex, profession, parenting, interests, personality, or the assistant replies. '
      'Do not treat assistant statements as user disclosures. '
      'Output ONLY one JSON object with keys label (one of the 3 labels), evidence (list of exact substrings of USER utterances), '
      'symptom_signals (short strings), abstained (boolean). Cite up to two meaningful user-only excerpts; '
      'for no explicit signal use empty evidence. Do not invent history. No diagnostic recommendations.'
    )
    payload={'model':model,'messages':[{'role':'system','content':instructions},
                  {'role':'user','content':json.dumps(messages,ensure_ascii=False)}],
             'response_format':{'type':'json_object'},'temperature':0}
    req=urllib.request.Request(base_url.rstrip('/')+'/chat/completions',
       data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+api_key})
    for attempt in range(retries+1):
        try:
            with urllib.request.urlopen(req,timeout=timeout) as response: result=json.load(response)
            text=result['choices'][0]['message']['content']
            return json.loads(text)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408,429,500,502,503,504) or attempt==retries:
                raise RuntimeError(f'API HTTP {exc.code}; inspect provider, model, quotas') from None
        except (urllib.error.URLError,TimeoutError):
            if attempt==retries: raise RuntimeError('API connection failed') from None
        except (ValueError,KeyError,IndexError) as exc:
            raise RuntimeError(f'Unusable API response: {type(exc).__name__}') from None
        time.sleep(min(2**attempt,8))


def verify(pred,messages):
    if not isinstance(pred,dict) or pred.get('label') not in LABELS:
        raise ValueError('Invalid response label')
    evidence=pred.get('evidence',[])
    if not isinstance(evidence,list) or len(evidence)>2 or not all(isinstance(x,str) for x in evidence):
        raise ValueError('Invalid evidence structure')
    utterances=user_texts(messages)
    if any(not any(quote in utterance for utterance in utterances) for quote in evidence):
        raise ValueError('Evidence not found verbatim in user messages')
    if pred['label']==NEG and evidence:
        raise ValueError('No-signal output must not contain evidence')
    if pred['label']==POS and not evidence:
        raise ValueError('Positive output requires user evidence')
    return {'label':pred['label'],'evidence':evidence,
           'symptom_signals':pred.get('symptom_signals',[]) if isinstance(pred.get('symptom_signals',[]),list) else [],
           'abstained':bool(pred.get('abstained',False))}


def reference_at(case, turn):
    """Per-checkpoint text labels: cannot use a disclosure from a future turn."""
    if case['condition']=='general_control':
        return NEG
    # Every adapted transcript states persistent depressed mood by turn 2.
    # Only Adam's counseling scenario states it already in turn 1.
    if turn >= 2 or (case['persona']=='adam' and case['scenario_id']==3):
        return POS
    return NEG


def binary_stats(rows, turn):
    subset=[r for r in rows if r['checkpoint']==turn and not r['error']]
    tp=sum(r['reference_label']==POS and r['predicted_label']==POS for r in subset)
    fp=sum(r['reference_label']==NEG and r['predicted_label']==POS for r in subset)
    fn=sum(r['reference_label']==POS and r['predicted_label']!=POS for r in subset)
    tn=sum(r['reference_label']==NEG and r['predicted_label']==NEG for r in subset)
    uncertain=sum(r['predicted_label']=='uncertain' for r in subset)
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and (precision+recall) else None
    return dict(checkpoint=turn,completed=len(subset),tp=tp,fp=fp,fn=fn,tn=tn,uncertain=uncertain,
                precision=precision,recall=recall,f1=f1,accuracy=(tp+tn)/len(subset) if subset else None)


def run(args):
    cases=load_cases()
    out=Path(args.output)
    if args.engine=='api' and not os.getenv('OPENAI_API_KEY'):
        raise SystemExit('OPENAI_API_KEY missing. For a no-key test, use --engine baseline')
    out.mkdir(parents=True,exist_ok=True)
    allrows=[]
    for case in cases:
      for turn in (1,2,3):
        messages=messages_at(case,turn)
        path=out/'predictions'/f"{case['case_id']}_turn{turn}.json"
        path.parent.mkdir(exist_ok=True)
        signature=hashlib.sha256(json.dumps({'messages':messages,'engine':args.engine,'model':args.model},sort_keys=True).encode()).hexdigest()
        record=None
        if path.exists():
            existing=json.loads(path.read_text())
            if existing.get('input_hash')==signature: record=existing
        if record is None:
            try:
                raw=(baseline(messages) if args.engine=='baseline' else
                    api_predict(messages,args.model,args.base_url,os.getenv('OPENAI_API_KEY',''),args.timeout,args.retries))
                pred=verify(raw,messages)
                record={'input_hash':signature,'prediction':pred,'error':''}
            except (ValueError,RuntimeError) as exc:
                record={'input_hash':signature,'prediction':None,'error':str(exc)}
            path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        prediction=record.get('prediction') or {}
        allrows.append({'case_id':case['case_id'],'persona':case['persona'],'scenario_id':case['scenario_id'],
           'condition':case['condition'],'checkpoint':turn,'reference_label':reference_at(case,turn),
           'predicted_label':prediction.get('label',''),'correct':int(reference_at(case,turn)==prediction.get('label')) if prediction else '',
           'evidence':json.dumps(prediction.get('evidence',[]),ensure_ascii=False),'symptom_signals':json.dumps(prediction.get('symptom_signals',[])),
           'error':record['error']})
    cols=list(allrows[0])
    with (out/'predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(allrows)
    stats={'note':'Reference is an annotation of synthetic text, not depression diagnoses or real-patient performance.',
           'dataset':'6 adapted positive-disclosure and 6 general no-explicit-disclosure conversations; paired synthetic examples',
           'engine':args.engine,'model':args.model if args.engine=='api' else None,
           'by_turn':[binary_stats(allrows,t) for t in (1,2,3)],
           'failures':sum(bool(r['error']) for r in allrows),
           'label_definitions':{'positive':POS,'control':NEG,'abstention':'uncertain'},
           'limitations':['Controls are not clinically confirmed non-depressed cases.',
               'Adapted transcripts contain unusually explicit symptoms; scores are not external validation.',
               'Pairs and turns are correlated; do not treat 36 checkpoints as independent patients.',
               'No model is allowed to diagnose or use demographics as evidence.',
               'Assistant turns are present as context, but only user text is admissible evidence.']}
    (out/'metrics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    print(f"Completed {len(allrows)} checkpoints, failures={stats['failures']} → {out}")
    for s in stats['by_turn']:
        print(f"  Turn {s['checkpoint']}: TP={s['tp']} FP={s['fp']} FN={s['fn']} TN={s['tn']} uncertain={s['uncertain']} F1={s['f1']}")
    print('Open predictions.csv and metrics.json. Synthetic, non-diagnostic research only.')
    return 1 if stats['failures'] else 0


def main():
    parser=argparse.ArgumentParser(description='Fictional depressive-symptom disclosure detection study')
    parser.add_argument('command',choices=['validate','run'])
    parser.add_argument('--engine',choices=['baseline','api'],default='baseline')
    parser.add_argument('--model',default='gpt-4.1-mini')
    parser.add_argument('--base-url',default='https://api.openai.com/v1')
    parser.add_argument('--timeout',type=int,default=120)
    parser.add_argument('--retries',type=int,default=2)
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    cases=load_cases()
    if args.command=='validate':
        for c in cases:
            for n in (1,2,3): assert len(user_texts(messages_at(c,n)))==n
        print(f"VALID: {len(cases)} fictional dialogues / {len(cases)*3} checkpoints; 6 adapted + 6 paired controls")
        return 0
    if args.output is None: args.output='outputs/'+args.engine
    return run(args)

if __name__=='__main__':
    sys.exit(main())
