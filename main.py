"""Python 3.11+ entry point for synthetic-only profiling research."""
import argparse
from pathlib import Path
from nlp_pipeline.config import read_config, read_slots
from nlp_pipeline.data import load_cases
from nlp_pipeline.runner import execute
from nlp_pipeline.demo import run_demo


def main():
    ap = argparse.ArgumentParser(description="Synthetic persona dialogue experiment")
    ap.add_argument("command", choices=["validate", "demo", "run", "simulate", "infer", "evaluate"])
    ap.add_argument("--config", default="config.toml")
    args = ap.parse_args()
    cfg = read_config(Path(args.config))
    if args.command == "validate":
        cases = load_cases(cfg['experiment']['data_dir'], read_slots(cfg['experiment']['slots_file']))
        print(f"VALID: {len(cases)} scenarios, {len({c['persona_id'] for c in cases})} fictional personas; "
              f"mode={cfg['experiment']['mode']}; checkpoints={cfg['experiment']['checkpoints']}; "
              f"repeats={cfg['experiment']['repeats']}")
        return 0
    if args.command == "demo":
        # Offline fixture, no API key, not a real experiment.
        cfg['experiment']['mode'] = 'passive'
        return run_demo(cfg)
    return execute(cfg, stage=args.command)

if __name__ == '__main__':
    raise SystemExit(main())
