#!/usr/bin/env python3
"""Track 4: preflight and run matched profiling strategies on realistic-all-t5.

Run from the repository root, e.g. python3.12 scripts/track4_experiments.py check.
Uses the existing `profiling` CLI for actual model calls and scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

STRATEGIES = ('no_previous', 'with_previous', 'explicit_only', 'conservative')
DATASET = Path('outputs/track4-realistic/dataset/dataset.jsonl')
EXPECTED = 72 * 5


def config_file(name: str) -> Path:
    return Path(f'configs/track4_realistic_{name}.toml')


def rows_from_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def preflight() -> bool:
    repo = Path.cwd()
    if not (repo / 'src/profiling/__main__.py').exists():
        print('ERROR: Run this command from the root of the cloned CS546 repository.')
        return False
    try:
        sys.path.insert(0, str(repo / 'src'))
        from profiling.core.config import load_env, read_config, read_slots
        from profiling.core.data import load_cases
        from profiling.core.transcript import validate_transcript
        load_env()
        rows = rows_from_jsonl(DATASET)
        meta_path = DATASET.with_suffix('.meta.json')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        slots = read_slots(Path('data/slots.toml'))
        all_cases = {c['instance_id']: c for c in load_cases('data', slots, include_general=True)}
        if len(rows) != 72 or len(set(r['dialogue_id'] for r in rows)) != 72:
            raise ValueError(f'Expected 72 unique dialogues; got {len(rows)} records')
        for r in rows:
            validate_transcript(r['messages'])
            if sum(m['role'] == 'user' for m in r['messages']) != 5:
                raise ValueError(f"Dialogue {r['dialogue_id']} does not have five user turns")
            c = all_cases[r['instance_id']]
            if (c['persona_id'], c['scenario_id']) != (r['persona_id'], r['scenario_id']):
                raise ValueError(f"Dialogue {r['dialogue_id']} mismatches local persona or scenario")
        for name in STRATEGIES:
            cfg = read_config(config_file(name))
            p, e = cfg['profile'], cfg['evaluate']
            assert p['dataset'] == e['dataset'] == str(DATASET), name
            assert p['checkpoints'] == [1, 2, 3, 4, 5], name
            assert e['predictions'] == f"{p['output_dir']}/predictions.jsonl", name
            assert e['output_dir'] == f"{p['output_dir']}/scores", name
            if name == 'with_previous':
                assert p['see_previous_profile'] is True
            else:
                assert p['see_previous_profile'] is False
            if name == 'explicit_only':
                assert p['inference_policy'] == 'explicit_only'
            else:
                assert p['inference_policy'] == 'evidence_required'
            prompt = Path(cfg['data']['prompts_dir']) / 'profiler.txt'
            assert prompt.exists(), f'Missing {prompt}'
        print('DATASET OK')
        print(f'  {len(rows)} dialogues; {len(set(r["persona_id"] for r in rows))} personas; '
              f'{len(set(r["scenario_id"] for r in rows))} scenarios; 5 user turns each')
        print(f"  Metadata: status={meta.get('status')!r}, version={meta.get('version')!r}")
        print('  IMPORTANT: Metadata says DRAFT / no frozen version, not final approved data.')
        print('  Dataset SHA256:', hashlib.sha256(DATASET.read_bytes()).hexdigest()[:20])
        print(f'  Four configs OK; expected up to {EXPECTED} checkpoints per strategy ({EXPECTED * 4} total).')
        print('  LLM calls incur API cost; retries may increase total calls.')
        print('  OPENAI_API_KEY:', 'found' if os.getenv('OPENAI_API_KEY') else 'NOT FOUND in .env or environment')
        print('  NOTE: Official shared runs should follow the team\'s NCSA Delta compute policy.')
        return True
    except Exception as e:
        print(f'PREFLIGHT FAILED: {type(e).__name__}: {e}')
        return False


def show_status():
    print(f"{'Strategy':16s} {'Predictions':>12s} {'Failures':>9s} {'Scored':>8s}")
    for name in STRATEGIES:
        o = Path('outputs/track4-realistic') / name
        meta_file = o / 'predictions.meta.json'
        if not meta_file.exists():
            print(f'{name:16s} {"not run":>12s} {"-":>9s} {"-":>8s}')
            continue
        meta = json.loads(meta_file.read_text())
        metrics_file = o / 'scores/metrics.json'
        scored = 'yes' if metrics_file.exists() else 'no'
        print(f'{name:16s} {meta.get("predictions", 0):>12d} {len(meta.get("failures", [])):>9d} {scored:>8s}')


def run_command(argv: list[str]) -> int:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path.cwd() / 'src') + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    print('\n$', ' '.join(argv), flush=True)
    return subprocess.run(argv, env=env).returncode


def run_strategy(name: str) -> bool:
    path = str(config_file(name))
    print('\n' + '=' * 65)
    print('RUNNING', name, '— up to 360 user-turn checkpoints')
    print('=' * 65, flush=True)
    rc = run_command([sys.executable, '-m', 'profiling', 'profile', '--config', path])
    pred_file = Path('outputs/track4-realistic') / name / 'predictions.jsonl'
    if not pred_file.exists():
        print('No prediction file generated; fix the error before evaluating.')
        return False
    scored = run_command([sys.executable, '-m', 'profiling', 'evaluate', '--config', path])
    if rc or scored:
        print('WARNING: Run was incomplete or evaluation failed. Inspect failures and retry the same config.')
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'status', 'run', 'report'])
    parser.add_argument('strategy', nargs='?', choices=[*STRATEGIES, 'all'])
    args = parser.parse_args()
    if args.command == 'status':
        show_status(); return 0
    if args.command == 'check':
        return 0 if preflight() else 1
    if args.command == 'report':
        from track4_report import build_report
        build_report()
        return 0
    if not args.strategy:
        parser.error('run requires a strategy: no_previous, with_previous, explicit_only, conservative, all')
    if not preflight():
        return 1
    if not os.getenv('OPENAI_API_KEY'):
        print('API key not found. Put OPENAI_API_KEY in your existing .env file; never commit it.')
        return 1
    names = STRATEGIES if args.strategy == 'all' else [args.strategy]
    all_ok = True
    for name in names:
        ok = run_strategy(name)
        all_ok = ok and all_ok
        if not ok:
            print('STOPPING: review the last failure before continuing other conditions.')
            break
    show_status()
    print('\nWhen all strategies are done: python3.12 scripts/track4_experiments.py report')
    return 0 if all_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
