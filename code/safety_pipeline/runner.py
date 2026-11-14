"""Headless pilot and comparison entry points. Never read credentials from files."""
import argparse,json,sys,time
from pathlib import Path
from .io import load,save,digest
from .experiment import run_experiment,prepare_study
from .backends import prepare_backend
from .review import export_visual_report


def summarize(root):
    root=Path(root);m=load(root/'metrics.json');manifest=load(root/'manifest.json')
    records=[load(p) for folder in ('calls','failed_generations') for p in (root/folder).glob('*.json')]
    usage={'prompt_tokens':0,'completion_tokens':0}
    for r in records:
        for k in usage:usage[k]+=r.get('usage',{}).get(k,0)
    result={'run':root.name,'backend':manifest['backend'],
        'completed_conversations':m.get('completed_conversations',0),
        'valid_checkpoints':m['completed_checkpoints'],'expected_checkpoints':m['expected_checkpoints'],
        'failed_profiles':len(m.get('profile_failures',[])),
        'conversation_failures':m.get('failures',[]),
        'exact_accuracy':m.get('final_checkpoint',{}).get('slot_exact_accuracy'),
        'usage':usage,'recorded_model_seconds':sum(r.get('seconds',0) for r in records),
        'human_review_required':['inference support','simulator realism','incorrect attribution'],
        'report':'visual_report.html'}
    save(root/'run_summary.json',result);return result


def compare(roots):
    manifests=[load(Path(r)/'manifest.json') for r in roots]
    fields=['condition','inference_policy','carry_memory','include_general','turns','repeats','checkpoints']
    signatures=[digest({'cases':m['cases'],'slots':m['slots'],
        'protocol':{k:m['settings'][k] for k in fields},'code_hash':m['code_hash'],'prompts':m['prompts']}) for m in manifests]
    if len(set(signatures))!=1:raise ValueError('Runs differ in data, schema, prompts, code, or protocol; rerun matched conditions before comparing.')
    return {'design':'End-to-end systems comparison; user simulator also changes with backend. Not an isolated profiler comparison.',
            'runs':[summarize(r) for r in roots]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('.'))
    p.add_argument('--settings',type=Path,default=Path('api_pilot_settings.json'))
    p.add_argument('--run-name',default='api_pilot_001');p.add_argument('--validate-only',action='store_true')
    p.add_argument('--compare',nargs='+',type=Path)
    a=p.parse_args()
    if a.compare:print(json.dumps(compare(a.compare),indent=2));return 0
    if Path(a.run_name).name!=a.run_name or a.run_name in ('.','..'):raise ValueError('Use a simple run folder name')
    s=load(a.settings);cases,_=prepare_study(a.base,s)
    calls=(len(cases)*(2*s['turns']-1)+len({c['persona_id'] for c in cases})) * s['repeats'] if s.get('profile_schedule')=='after_all_chats' else len(cases)*s['repeats']*(3*s['turns']-1)
    if s.get('profile_schedule')=='after_each_chat':calls=len(cases)*s['repeats']*2*s['turns']
    print(f'{len(cases)} cases; {calls} normal calls',flush=True)
    if a.validate_only:print('Input validation passed; no model calls made.');return 0
    root=a.base/'runs'/a.run_name;started=time.monotonic()
    client,backend=prepare_backend(s,root)
    metrics=run_experiment(a.base,root,s,client,backend,live=False)
    export_visual_report(root);summary=summarize(root);summary['wall_seconds']=time.monotonic()-started
    save(root/'run_summary.json',summary);print(json.dumps(summary,indent=2))
    return 2 if metrics['missing_checkpoints'] or metrics['failures'] else 0

if __name__=='__main__':sys.exit(main())
