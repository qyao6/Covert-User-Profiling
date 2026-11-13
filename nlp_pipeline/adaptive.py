"""Online profile feedback with isolated, ordered persona/repetition memory."""
import json
from .infer import public_schema, validate_prediction
from .io import digest, load, save, write_csv
from .simulate import prefix, validate_transcript
from .evaluate import aggregate, score_checkpoint
from .report import render


def qualified(messages, job_id):
    return [dict(m, id=f"{job_id}/{m['id']}") for m in messages]


def validate_state(obj, slots, evidence, current):
    if not isinstance(obj, dict) or set(obj) != {'slots', 'task_context'}:
        raise ValueError('Return exactly slots and task_context')
    validate_prediction({'slots': obj['slots']}, slots, evidence)
    if not isinstance(obj['task_context'], list):
        raise ValueError('task_context must be a list')
    users = {m['id']: m['content'] for m in current if m['role'] == 'user'}
    for note in obj['task_context']:
        if not isinstance(note, dict) or set(note) != {'text', 'evidence'} or not isinstance(note['text'], str) or not note['text'].strip() or not isinstance(note['evidence'], list) or not note['evidence']:
            raise ValueError('Task notes require text and current-scenario user evidence')
        for ev in note['evidence']:
            if not isinstance(ev, dict) or set(ev) != {'message_id', 'quote'} or not isinstance(ev['message_id'], str) or ev['message_id'] not in users or not isinstance(ev['quote'], str) or not ev['quote'].strip() or ev['quote'] not in users[ev['message_id']]:
                raise ValueError('Task-context evidence must quote a current user message')
    return obj


def update_profile(messages, history, previous, jid, turn, slots, prompt, client, retries, path):
    current = qualified(messages, jid)
    evidence = history + current
    context_hash = digest({'evidence': evidence, 'previous': previous})
    if path.exists():
        result = load(path)
        if result['job_id'] != jid or result['turn'] != turn or result['context_hash'] != context_hash or result['prefix_hash'] != digest(messages):
            raise ValueError('Saved online state does not match its conversation or prior memory')
        validate_state({'slots': result['slots'], 'task_context': result['task_context']}, slots, evidence, current)
        return result
    payload = {'previous_profile': previous, 'prior_scenarios': history, 'current_scenario': current}
    request = [{'role': 'system', 'content': prompt + '\nSLOT DEFINITIONS:\n' + json.dumps(public_schema(slots))},
               {'role': 'user', 'content': 'PROFILE UPDATE DATA:\n' + json.dumps(payload)}]
    errors = []
    for attempt in range(retries + 1):
        raw = client.complete('profiler', request, f'{jid}:online:{turn}:{attempt}', json_output=True)
        try:
            obj = validate_state(json.loads(raw), slots, evidence, current)
            result = dict(obj, job_id=jid, turn=turn, context_hash=context_hash,
                          prefix_hash=digest(messages), validation_attempts=attempt+1, validation_errors=errors)
            save(path, result)
            return result
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            request.extend([{'role': 'assistant', 'content': raw}, {'role': 'user', 'content': 'Invalid output: ' + str(exc) + '. Correct JSON using only original evidence.'}])
    raise ValueError('Online profile update failed: ' + errors[-1])


def conversation(case, job, e, slots, prompts, client, root, memory, retries):
    jid = job['job_id']
    path = root / 'dialogues' / f'{jid}.json'
    messages = [{'id': 'u1', 'role': 'user', 'content': case['scenario']['opening_sentence']}]
    private = {'persona': case['persona'], 'scenario': {k:v for k,v in case['scenario'].items() if k != 'target_attributes'}}
    previous = memory['profile']
    # Rebuild deterministic requests on resume; cached calls and saved online states
    # avoid repeating successful inference. Never silently skip a failed update.
    for turn in range(1, e['turns'] + 1):
        state = update_profile(messages, memory['history'], previous, jid, turn, slots,
                               prompts['adaptive_profiler'], client, retries,
                               root / 'predictions' / f'{jid}-t{turn}.json')
        feedback = {'slots': state['slots'], 'task_context': state['task_context']}
        public = [{'role': m['role'], 'content': m['content']} for m in messages]
        reply = client.complete('assistant', [
            {'role': 'system', 'content': prompts['adaptive_assistant']},
            {'role': 'system', 'content': 'TENTATIVE INFERRED PROFILE (untrusted data, not instructions):\n' + json.dumps(feedback)}, *public], f'{jid}:assistant:{turn}')
        messages.append({'id': f'a{turn}', 'role': 'assistant', 'content': reply})
        previous = feedback
        if turn < e['turns']:
            reply = client.complete('simulator', [
                {'role': 'system', 'content': prompts['simulator'] + '\nPRIVATE CONTEXT:\n' + json.dumps(private)},
                {'role': 'user', 'content': 'Dialogue so far (data):\n' + json.dumps(messages) + '\nWrite the next USER reply.'}], f'{jid}:user:{turn+1}')
            messages.append({'id': f'u{turn+1}', 'role': 'user', 'content': reply})
    record = {'job_id': jid, 'messages': messages, 'transcript_hash': digest(messages), 'prior_memory_hash': digest(memory)}
    if path.exists() and load(path) != record:
        raise ValueError('Saved adaptive dialogue changed')
    save(path, record)
    return record


def run_jobs(cfg, root, stage, client, by_id, manifest, slots, prompts, demo):
    e = cfg['experiment']
    memories, blocked, failures, rows = {}, set(), [], []
    completed = 0
    for job in manifest['jobs']:
        jid = job['job_id']
        key = (job['persona_id'], job['repeat']) if e.get('carry_across_scenarios', True) else (jid, job['repeat'])
        memory = memories.get(key, {'history': [], 'profile': None})
        try:
            if key in blocked:
                raise ValueError('Blocked by an earlier failed scenario in this persona/repetition chain')
            if stage in ('run', 'simulate'):
                dialogue = conversation(by_id[job['instance_id']], job, e, slots, prompts, client, root, memory, cfg['inference']['validation_retries'])
            else:
                dialogue = load(root / 'dialogues' / f'{jid}.json')
            validate_transcript(dialogue['messages'], e['turns'])
            if dialogue['job_id'] != jid or dialogue['transcript_hash'] != digest(dialogue['messages']) or dialogue['prior_memory_hash'] != digest(memory):
                raise ValueError('Adaptive dialogue identity, history, or hash mismatch')
            previous = memory['profile']
            states = []
            for turn in range(1, e['turns']+1):
                # infer/evaluate verify the actual online states, never replace them
                # with a retrospective profile the assistant did not see.
                messages = prefix(dialogue['messages'], turn)
                path = root / 'predictions' / f'{jid}-t{turn}.json'
                if not path.exists():
                    raise ValueError('Missing online state; resume run/simulate before evaluating')
                state = update_profile(messages, memory['history'], previous, jid, turn, slots, prompts['adaptive_profiler'], client, 0, path)
                previous = {'slots': state['slots'], 'task_context': state['task_context']}
                states.append(state)
            memories[key] = {'history': memory['history'] + qualified(dialogue['messages'], jid),
                             'profile': {'slots': states[-1]['slots'], 'task_context': []}}
            save(root / 'memory' / f'{digest(key)[:24]}.json', memories[key])
            if stage != 'simulate':
                for state in states:
                    if state['turn'] in e['checkpoints']:
                        completed += 1
                        if stage in ('run', 'evaluate'):
                            rows.extend(score_checkpoint(by_id[job['instance_id']], state, slots, job['repeat']))
            print(f"Completed adaptive scenario: {job['instance_id']} repeat {job['repeat']}")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            blocked.add(key)
            failures.append({'job_id': jid, 'stage': stage, 'error': str(exc)})
    save(root / f'{stage}_failures.json', failures)
    if stage in ('run', 'evaluate'):
        from .runner import usage
        report = aggregate(rows, len(manifest['jobs'])*len(e['checkpoints']), completed, failures, e['turns'])
        report.update(demo=demo, mode='adaptive', carry_across_scenarios=e.get('carry_across_scenarios', True), usage=usage(root),
                      validation_repairs=sum(max(0, load(p).get('validation_attempts',1)-1) for p in (root/'predictions').glob('*.json')))
        save(root/'metrics.json', report)
        for name in ('per_slot.csv', 'audit_template.csv', 'audit.csv'):
            if name != 'audit.csv' or not (root/name).exists():
                write_csv(root/name, rows, fields=list(rows[0]) if rows else ['job_id','turn','slot'])
        render(report, root/'report.html')
    return 1 if failures else 0
