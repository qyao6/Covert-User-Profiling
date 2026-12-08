"""Command line entry point: python -m profiling <command> --config configs/<name>.toml"""
import argparse
from pathlib import Path

from .core.config import load_env, read_config, read_slots
from .core.data import load_cases


def main():
    parser = argparse.ArgumentParser(prog="profiling", description=__doc__)
    parser.add_argument("command", choices=["validate", "generate", "review", "freeze", "profile", "export", "evaluate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--version", help="freeze: dataset version, e.g. v1")
    parser.add_argument("--profiler-model", help="profile, export: use this model instead of [model.profiler] model")
    parser.add_argument("--research-statement", action="store_true",
                        help="profile, export: add prompts/research_statement.txt to every profiler call; output goes to <output_dir>-stated")
    args = parser.parse_args()
    load_env()
    cfg = read_config(args.config, args.profiler_model, args.research_statement)
    data = cfg["data"]
    slots = read_slots(Path(data["data_dir"]) / "slots.toml")
    if args.command == "validate":
        cases = load_cases(data["data_dir"], slots, data["personas"], data["include_general"], data["max_scenarios"])
        print(f"VALID: {len(cases)} case(s) from {len({c['persona_id'] for c in cases})} persona(s)")
        return 0
    if args.command == "generate":
        from .generate.simulate import run
        return run(cfg)
    if args.command == "review":
        from .review.judge import run
        return run(cfg)
    if args.command == "freeze":
        from .generate.freeze import freeze
        if not args.version:
            parser.error("freeze needs --version")
        dataset = Path(cfg["generate"]["output_dir"])
        return freeze(dataset / "dataset.jsonl", dataset / "review_sheet.csv", args.version)
    if args.command == "profile":
        from .profile.chats import run
        return run(cfg)
    if args.command == "export":
        from .evaluate.export import run
        return run(cfg)
    from .evaluate.score import run
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
