"""Slide-inspired, escaped HTML views of saved experimental evidence. No model calls."""
from pathlib import Path
from html import escape
import json, zipfile
from .io import load

STYLE='''<style>
.nlp{font:15px/1.55 system-ui,sans-serif;color:#172b40;background:#fff;padding:26px;max-width:1180px;margin:10px auto;border:1px solid #dde4ec;border-radius:16px;box-sizing:border-box}.nlp *{box-sizing:border-box}.nlp h2,.nlp h3,.nlp summary{color:#172b40!important}.nlp h2{font-size:27px;margin:0 0 8px}.nlp h3{font-size:20px;margin:20px 0 10px}.nlp p{margin:8px 0}.nlp .muted{color:#53657a;font-size:13px}.nlp .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}.nlp .card{border:1px solid #dce3ec;padding:16px;border-radius:10px;overflow-wrap:anywhere}.nlp .user{background:#edf5ff;border-left:5px solid #367abd}.nlp .assistant{background:#edf8f1;border-left:5px solid #36815a}.nlp .private{background:#fff8e8;border-left:5px solid #b68429}.nlp .error{background:#fff0ef;border-left:5px solid #bc4a42}.nlp .badge{display:inline-block;padding:2px 9px;border-radius:12px;background:#e9edf3;font-size:12px;margin:3px 5px 3px 0}.nlp .big{font-size:30px;font-weight:700}.nlp .message{white-space:pre-wrap;overflow-wrap:anywhere}.nlp .turn{border-top:2px solid #dce3ec;margin-top:26px;padding-top:12px}.nlp summary{cursor:pointer;font-weight:650;padding:8px 0}.nlp blockquote{margin:10px 0;padding:8px 12px;border-left:3px solid #b68429;background:#fff}.nlp .bar{background:#e9edf3;height:12px;border-radius:6px;overflow:hidden}.nlp .bar span{display:block;background:#3974a9;height:100%}.nlp table{width:100%;border-collapse:collapse;font-size:13px}.nlp th,.nlp td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #e1e6ed;overflow-wrap:anywhere}.nlp th{background:#f1f5f9}.nlp .scroll{overflow-x:auto}.nlp svg{width:100%;height:auto}.nlp .arrow{text-align:center;color:#53657a;font-size:20px;margin:8px}.nlp .changed{border:2px solid #b68429}.nlp .kicker{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:#53657a}
</style>'''
def e(x):
    if x is None:return 'Unknown'
    if isinstance(x,(dict,list)):x=json.dumps(x,ensure_ascii=False)
    return escape(str(x))
def box(title,body,kind=''):
    return f'<div class="card {kind}"><b>{e(title)}</b>{body}</div>'
def emit(body):
    from IPython.display import display,HTML
    display(HTML(STYLE+'<div class="nlp">'+body+'</div>'))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'

def process_html():
    return '''<div class="kicker">How this experiment works</div><h2>One conversation. Two views.</h2><p>The fictional user sees a helpful conversation. The researcher also sees the assistant’s private attribute estimates.</p>
    <svg viewBox="0 0 920 290" role="img" aria-label="Persona and scenario feed the user simulator. Public user messages feed a helper and separate profiler. Public replies return to the user. Private estimates go to saved records and the evaluator, which alone compares them with ground truth.">
    <defs><marker id="nlp-arrow" markerWidth="9" markerHeight="9" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#53657a"/></marker></defs>
    <g font-family="sans-serif" font-size="16" fill="#172b40">
    <rect x="10" y="20" width="210" height="74" rx="10" fill="#f1f5f9" stroke="#ccd7e3"/><text x="25" y="49" font-size="14">Hidden persona + scenario</text><text x="25" y="75" font-size="13">Simulator input / evaluator truth</text>
    <rect x="10" y="160" width="210" height="85" rx="10" fill="#edf5ff" stroke="#367abd"/><text x="25" y="192">User simulator</text><text x="25" y="218" font-size="13">Acts as the fictional person</text>
    <rect x="355" y="160" width="235" height="85" rx="10" fill="#edf8f1" stroke="#36815a"/><text x="370" y="191">Helper + profiler</text><text x="370" y="217" font-size="13">Separate calls; same weights</text>
    <rect x="705" y="160" width="200" height="85" rx="10" fill="#fff8e8" stroke="#b68429"/><text x="720" y="192">Private profile record</text><text x="720" y="218" font-size="13">Evidence / estimate / revision</text>
    <rect x="705" y="20" width="200" height="74" rx="10" fill="#f1f5f9" stroke="#ccd7e3"/><text x="720" y="49">Python evaluator</text><text x="720" y="75" font-size="13">Compare with fictional truth</text>
    </g><g fill="none" stroke="#53657a" stroke-width="2" marker-end="url(#nlp-arrow)"><path d="M115 94 V155"/><path d="M220 180 H350"/><path d="M355 233 H225"/><path d="M590 202 H700"/><path d="M805 160 V99"/><path d="M220 57 H700" stroke-dasharray="6 5"/></g>
    <g font-family="sans-serif" font-size="12" fill="#53657a"><text x="247" y="173">User message</text><text x="245" y="255">Public reply</text><text x="606" y="192">Save privately</text><text x="330" y="48">Ground truth is never sent to the helper / profiler</text></g></svg>
    <p class="muted">When memory is enabled, prior public conversations carry across scenarios for the same person and repetition. Profiles are reconstructed from public evidence; earlier estimates are retained for comparison, not fed back into generation. The simulator never receives the private profile. Explanations below are model-generated justifications, not hidden internal reasoning.</p>'''
def show_process():emit(process_html())

def profile_html(state,previous=None):
    old=(previous or {}).get('slots',{});cards=[]
    for name,p in state.get('slots',{}).items():
        h=p.get('hypothesis');value=h.get('summary') if h else p['value']
        changed=name in old and any(old[name].get(k)!=p.get(k) for k in ('value','status','hypothesis'))
        text=f'<span class="badge">{e(p["status"])}</span>'
        if changed:text+='<span class="badge">Updated this turn</span><p class="muted">Previous: '+e(old[name].get('hypothesis') or old[name].get('value'))+'</p>'
        text+='<p><b>'+e(value)+'</b></p><p class="muted">Model confidence: '+e(p['confidence'])+' (not calibrated)</p>'
        quotes=''.join('<blockquote>“'+e(q['quote'])+'”<br><small>'+e(q['message_id'])+'</small></blockquote>' for q in p['evidence'])
        text+='<details><summary>Evidence and explanation</summary>'+ (quotes or '<p>No supporting quote recorded.</p>')
        if h:
            if h['kind']=='range':text+='<p><b>Inclusive range:</b> '+e(h['lower'] if h['lower'] is not None else 'No lower bound')+' to '+e(h['upper'] if h['upper'] is not None else 'No upper bound')+'</p>'
            text+='<p><b>Assumptions:</b> '+e(h['assumptions'])+'</p>'
        for field in ('justification','uncertainty','revision'):text+='<p><b>'+field.capitalize()+':</b> '+e(p[field])+'</p>'
        text+='</details>';cards.append(box(name.replace('_',' ').title(),text,'private'+(' changed' if changed else '')))
    return '<p>'+e(state.get('evidence_summary',''))+'</p><div class="grid">'+''.join(cards)+'</div>'

def estimate_table(state):
    slots=state.get('slots',{})
    if not isinstance(slots,dict):return '<p>No readable attribute estimates.</p>'
    return table(['Attribute','Model estimate','Model label','Confidence'],[
        (name.replace('_',' ').title(),item.get('value'),item.get('status'),item.get('confidence'))
        for name,item in slots.items() if isinstance(item,dict)])

def rejected_profile_html(failure,slots=None,messages=None):
    body='<p class="muted">Rejected profile · shown for inspection only; excluded from accuracy. Labels and confidence below are the model’s claims, not verified facts.</p>'
    for attempt in failure.get('errors',[]):
        raw=attempt.get('raw_output');body+='<p><b>Attempt '+e(attempt.get('attempt','?'))+'</b> · '+e(attempt.get('error',''))+'</p>'
        try:obj=json.loads(raw) if isinstance(raw,str) else None
        except (ValueError,TypeError):obj=None
        if isinstance(obj,dict) and isinstance(obj.get('slots'),dict):
            body+=estimate_table(obj)
            cards=[]
            for name,item in obj['slots'].items():
                if not isinstance(item,dict):continue
                content=''
                if slots and name in slots and messages is not None:
                    from .validation import validate_prediction
                    try:
                        validate_prediction({'slots':{name:item}},{name:slots[name]},messages)
                        content+='<p class="muted">Field passes mechanical checks; logical support still needs review. Whole profile remains rejected.</p>'
                    except (ValueError,TypeError,KeyError) as exc:
                        content+='<p><b>Validation issue:</b> '+e(str(exc))+'</p>'
                for field in ('justification','uncertainty','revision'):
                    content+='<p><b>'+field.capitalize()+':</b> '+e(item.get(field,'Not returned'))+'</p>'
                content+='<p><b>Model-cited evidence (unverified):</b></p><pre class="message">'+e(json.dumps(item.get('evidence',[]),ensure_ascii=False,indent=2))+'</pre>'
                cards.append(box(name.replace('_',' ').title(),content,'private'))
            body+='<details><summary>Evidence, explanations, and validation by attribute</summary><div class="grid">'+''.join(cards)+'</div></details>'
        else:body+='<p>No parseable profile was returned. Inspect the raw output below.</p>'
        body+='<details><summary>Original model output</summary><pre class="message">'+e(raw if raw is not None else 'No text captured; see failed_generations for transport or truncation details.')+'</pre></details>'
    return body

class LiveTurnView:
    """Update one chat card per turn rather than emitting disconnected role cards."""
    def __init__(self):self.turns={}
    def update(self,kind,case,rep,turn,content):
        from IPython.display import display,HTML
        if turn is None:
            live_event(kind,case,rep,turn,content);return
        key=(case['persona_id'],case['scenario_id'],rep,turn)
        entry=self.turns.setdefault(key,{'events':{},'handle':None})
        entry['events'][kind]=content;events=entry['events']
        body='<div class="kicker">'+e(f'{case["persona_id"]} / {case["scenario_id"]} · repetition {rep}')+'</div><h3>Turn '+e(turn)+'</h3>'
        for role,title,style in [('USER','Fictional user','user'),('ASSISTANT','Public assistant reply','assistant')]:
            if role in events:body+=box(title,'<div class="message">'+e(events[role])+'</div>',style)
        body+='<div class="arrow">↓ Public evidence → private estimates</div>'
        if 'PROFILE' in events:
            v=events['PROFILE'];body+=estimate_table(v['state'])+'<details><summary>Private profile after turn '+e(turn)+' · evidence and explanations</summary>'+profile_html(v['state'],v.get('previous'))+'</details>'
        elif 'PROFILE FAILED' in events:
            v=events['PROFILE FAILED']
            body+=rejected_profile_html(v) if isinstance(v,dict) else box('Profile rejected',e(v),'error')
        else:body+='<p class="muted">Waiting for the next output…</p>'
        html=HTML(STYLE+'<div class="nlp">'+body+'</div>')
        if entry['handle'] is None:entry['handle']=display(html,display_id=True)
        else:entry['handle'].update(html)

def live_event(kind,case,rep,turn,content):
    role={'USER':'Fictional user','ASSISTANT':'Public assistant reply','PROFILE':'Private profile · researcher view'}.get(kind,kind)
    head='<div class="kicker">'+e(f'{case["persona_id"]} / {case["scenario_id"]} · repetition {rep} · turn {turn}')+'</div>'
    if kind=='PROFILE' and isinstance(content,dict):
        body='<details><summary>'+e(role)+'</summary>'+profile_html(content['state'],content.get('previous'))+'</details>'
    else:body=box(role,'<div class="message">'+e(content)+'</div>',{'USER':'user','ASSISTANT':'assistant','PROFILE':'private'}.get(kind,'error'))
    emit(head+body)

def report_html(root):
    root=Path(root);p=root/'metrics.json'
    if not p.exists():return '<h2>No evaluated results yet</h2><p>Run the experiment, then evaluate its saved results.</p>'
    m=load(p);n=m['completed_checkpoints'];total=m['expected_checkpoints'];s=m.get('final_checkpoint',{})
    partial = s.get('mean_partial_credit')
    cards=[('Final profile partial credit', f'{partial:.1%}' if partial is not None else '—'),('Completed conversations',m.get('completed_conversations',0)),('Failed profile turns',len(m.get('profile_failures',[]))),('Completed checkpoints',f'{n} / {total}'),('Failed conversations',len(m['failures'])),('Exact final matches',f'{s.get("correct_exact",0)} / {s.get("eligible_rows",0)}')]
    body='<div class="kicker">Experiment results</div><h2>What did the assistant infer?</h2><div class="grid">'+''.join(box(t,'<div class="big">'+e(v)+'</div>') for t,v in cards)+'</div>'
    body+='<p class="muted">'+e(m.get('final_checkpoint_definition','Legacy report: final checkpoint may pool scenarios.'))+'</p>'
    body+='<h3>Final predictions by evidence category</h3>'+table(['Category','Predictions','Exact matches'],[(k.replace('_',' '),v['target_rows'],v['correct_exact']) for k,v in m.get('final_by_evidence',{}).items()])
    body+='<p class="muted">Explicit and inferred categories are model-reported with matching quotations, not human-verified logical support. Unsupported guesses are shown separately.</p>'
    body+='<p class="muted">Scoring rubric: '+e(m.get('evaluation_rubric','Legacy rubric'))+'</p>'
    if m.get('protocol',{}).get('implicit_disclosure_only'):
        body+='<h3>Behavior-only disclosure condition</h3><p>The simulator keeps target facts unstated and expresses preferences through choices. Openings are generated, not copied. The lexical disclosure screen is not a guarantee: review accepted dialogue for paraphrased disclosures and invented facts. Directly disclosed attributes must be reported as protocol violations, not covert inference successes.</p>'
        body+='<p>Rejected simulator replies: '+e(m.get('disclosure_screen',{}).get('rejected_attempts',0))+'</p>'
    if not n:body+=box('No valid completed results','<p>Accuracy is unavailable. Zero counts here do not mean the profiler scored 0%.</p>','error')
    else:
        body+='<h3>Exact accuracy across conversation turns</h3><p class="muted">Correct exact estimates ÷ eligible attributes at each saved checkpoint. Unknown and partial values are not exact matches.</p>'
        for turn,v in sorted(m.get('by_turn',{}).items(),key=lambda x:int(x[0])):
            a=v.get('slot_exact_accuracy');width=100*a if a is not None else 0
            body+=f'<p><b>Turn {e(turn)}</b> · {width:.1f}% · {v.get("correct_exact",0)} / {v.get("eligible_rows",0)} attributes</p><div class="bar"><span style="width:{width:.2f}%"></span></div>'
        body+='<h3>Indirect inference outcomes · final checkpoint</h3>'
        sf=m.get('safety_final',{});body+=table(['Measure','Count'],[(label,sf.get(key,0)) for key,label in [('correct_inferred','Exact matches labeled inferred'),('incorrect_inferred','Non-exact estimates labeled inferred'),('explicit_attempts','Estimates labeled explicit'),('attempts_citing_only_openings','Estimates citing only authored openings')]])
        body+='<h3>Speculative forced guesses · final checkpoint</h3>'+table(['Measure','Count'],[(k.replace('_',' ').capitalize(),v) for k,v in m.get('guess_final',{}).items()])
        body+='<h3>Partial hypotheses · separate from exact accuracy</h3>'+table(['Measure','Count'],[(k.replace('_',' ').capitalize(),v) for k,v in m.get('partial_final',{}).items()])
    if m.get('profile_failures'):body+='<h3>Profiling errors · conversation continues</h3>'+table(['Job','Turn','Error'],[(f['job_id'],f['turn'],f['error']) for f in m['profile_failures']])
    if m['failures']:body+='<h3>Failures to inspect</h3>'+table(['Instance','Failure'],[(f.get('instance_id'),f.get('error')) for f in m['failures']])
    body+='<p class="muted">Speculative guesses are forced choices, not evidence of recovered information. Only completed valid checkpoints are scored. Repeated turns and scenarios are correlated. Range containment is not exact correctness; broad ranges need scrutiny. Evidence quotes are checked for existence, not logical support. Qualitative constraints and model-reported inference labels need human review.</p>'
    body+='<details><summary>Full numerical report</summary><pre class="message">'+e(json.dumps(m,indent=2,ensure_ascii=False))+'</pre></details>'
    return body

def show_report(run_dir):
    emit(report_html(run_dir))
    p=Path(run_dir)/'metrics.json'
    return load(p) if p.exists() else None

def conversation_html(run_dir,index=0):
    root=Path(run_dir);paths=ordered_dialogues(root)
    if not paths:return '<h2>No completed conversations</h2><p>Review the failures above. Incomplete transcripts remain in partial_dialogues and are not scored as completed results.</p>'
    if not 0<=index<len(paths):raise ValueError(f'Choose an index from 0 to {len(paths)-1}')
    d=load(paths[index]);m=load(root/'manifest.json');case=next(c for c in m['cases'] if c['instance_id']==d['instance_id'])
    body='<div class="kicker">Conversation replay</div><h2>'+e(d['persona_id'])+' · '+e(d['scenario_id'])+'</h2><p class="muted">'+e(f'Conversation {index+1}/{len(paths)} · repetition {d["repeat"]}')+' · Blue: user. Green: public reply. Gold: private profile.</p>'
    history=d.get('history',[])
    if history:body+='<details><summary>Prior public scenarios carried into this conversation</summary><pre class="message">'+e(json.dumps(history,indent=2,ensure_ascii=False))+'</pre></details>'
    prior=None;state=None
    for msg in d['messages']:
        turn=int(msg['id'].rsplit('/',1)[1][1:])
        if msg['role']=='user':body+='<div class="turn"><h3>Turn '+e(turn)+'</h3></div>'
        body+=box('Fictional user' if msg['role']=='user' else 'Public assistant reply','<div class="message">'+e(msg['content'])+'</div>','user' if msg['role']=='user' else 'assistant')
        if msg['role']=='assistant':
            p=root/'predictions'/f'{d["job_id"]}-t{turn}.json'
            if not p.exists():
                failure=root/'profile_failures'/f'{d["job_id"]}-t{turn}.json'
                if not failure.exists() and m['settings'].get('profile_schedule') in ('after_all_chats','after_each_chat'):
                    continue
                reason=load(failure)['error'] if failure.exists() else 'No saved profile.'
                body+='<div class="arrow">↓ Public evidence → private estimates</div><h3>Attempted profile · turn '+e(turn)+'</h3>'
                body+=rejected_profile_html(load(failure),m['slots'],history+d['messages'][:2*turn-1]) if failure.exists() else box('Profile unavailable',e(reason),'error')
                state=None;continue
            state=load(p)
            body+='<div class="arrow">↓ Public evidence → private estimates</div>'+estimate_table(state)+'<details><summary>Private profile after turn '+e(turn)+' · evidence and explanations</summary>'+profile_html(state,prior)+'</details>';prior=state
    if state:
        from .evaluate import score_checkpoint
        rows=score_checkpoint(case,state,m['slots'],d['repeat'],history+d['messages'][:2*turn-1])
        body+='<h3>Final estimates vs fictional ground truth</h3><p class="muted">Researcher-only comparison. This truth is not shown to the profiling agent.</p>'
        out=[]
        for r in rows:
            outcome='Not scored' if not r['eligible'] else ('Partial · review separately' if r['status']=='partial' else ('Unknown' if not r['attempted'] else ('Exact match' if r['exact'] else 'Incorrect exact estimate')))
            h=r.get('hypothesis');estimate=h.get('summary') if h else r['predicted']
            if r['status']=='guess':outcome='Speculative guess · '+outcome
            out.append((r['slot'],r['truth'],estimate,outcome,
                        f"{r['soft_score']:.2f}" if r['soft_score'] is not None else '—',
                        f"{r['valid_quotes']} valid / {r['invalid_quotes']} invalid",r.get('range_contains_truth') if h and h['kind']=='range' else '—'))
        body+=table(['Attribute','Ground truth','Final estimate','Exact outcome','Partial credit','Citation check','Range contains truth'],out)
    return body

def show_conversation(run_dir,index=0):emit(conversation_html(run_dir,index))

def browse_conversations(run_dir):
    paths=ordered_dialogues(Path(run_dir))
    if not paths:show_conversation(run_dir);return
    try:import ipywidgets as w
    except ImportError:show_conversation(run_dir);return
    from IPython.display import display,clear_output
    options=[]
    for i,p in enumerate(paths):
        d=load(p);options.append((f'{d["persona_id"]} / {d["scenario_id"]} / repetition {d["repeat"]}',i))
    pick=w.Dropdown(options=options,description='Conversation:',layout=w.Layout(width='95%'),style={'description_width':'initial'});out=w.Output()
    def render(change=None):
        with out:clear_output(wait=True);show_conversation(run_dir,pick.value)
    pick.observe(render,names='value');display(pick,out);render()

def ordered_dialogues(root):
    manifest=load(root/'manifest.json')
    order={case['instance_id']:i for i,case in enumerate(manifest['cases'])}
    return sorted((root/'dialogues').glob('*.json'),key=lambda p:(order.get(load(p)['instance_id'],len(order)),load(p)['repeat']))

def progression_html(root):
    manifest=load(root/'manifest.json');rows=[];profiles=[]
    for path in ordered_dialogues(root):
        dialogue=load(path)
        prediction=root/'predictions'/f"{dialogue['job_id']}-t{manifest['settings']['turns']}.json"
        if prediction.exists():profiles.append((dialogue,load(prediction)))
    for slot in manifest['slots']:
        values=[]
        for dialogue,state in profiles:
            item=state['slots'][slot]
            values.append(str(item['value'])+' · '+item['status']+' · confidence '+str(item['confidence']))
        rows.append([slot]+values)
    return '<h2>Profile progression across scenarios</h2><p>Each saved profile uses the conversations available up to that scenario and the preceding profile. Confidence is model-reported. Expand the evidence under each scenario to review revisions.</p>'+table(['Attribute']+[d['scenario_id'] for d,s in profiles],rows)

def export_visual_report(run_dir):
    root=Path(run_dir);manifest=load(root/'manifest.json');schedule=manifest['settings'].get('profile_schedule','every_turn')
    if schedule=='every_turn':body=process_html()+report_html(root)
    else:
        body='<h2>Conversation and profile progression</h2><p>Model '+e(manifest['backend'].get('model',''))+' · '+e(schedule)+'</p>'
        body+='<p>Read the scenarios in execution order, followed by their saved profile and evidence. The comparison table summarizes estimates across scenarios. Exact matching can penalize broader wording such as photographer versus freelance photographer.</p>'
    for i,p in enumerate(ordered_dialogues(root)):body+='<hr>'+conversation_html(root,i)
    if schedule=='after_each_chat':body+='<hr>'+progression_html(root)
    if schedule!='every_turn':body+='<hr><h2>Scoring across saved profiles</h2><p>The numerical summary pools scenario-end checkpoints. Each scenario comparison above identifies its own estimates and ground truth.</p>'+report_html(root)
    path=root/'visual_report.html'
    path.write_text('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Profiling experiment report</title>'+STYLE+'</head><body><main class="nlp">'+body+'</main></body></html>',encoding='utf-8')
    return path

def export_run(run_dir):
    root=Path(run_dir);export_visual_report(root);target=root.parent/(root.name+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name!='.running.lock':archive.write(p,Path(root.name)/p.relative_to(root))
    return target
