import argparse
import json
from pathlib import Path

from .experiment import compare, validate
from .orders import LAYOUTS, generate_order, parse_seed, run_batch
from .simulation import SCENARIOS


def seed_argument(value: str) -> int:
    try:
        return parse_seed(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="MetaArena logistics prototype")
    parser.add_argument("--validate", action="store_true", help="run the acceptance checks")
    parser.add_argument("--export", type=Path, help="export all comparison replay frames as JSON")
    parser.add_argument("--batch", type=int, metavar="COUNT", help="compare policies on COUNT seeds")
    parser.add_argument("--seed", type=seed_argument, help="order seed or the first batch seed")
    parser.add_argument("--split", choices=LAYOUTS, help="layout pool for a seeded export or batch")
    parser.add_argument("--report", type=Path, help="save the full batch report as JSON")
    args = parser.parse_args()
    batch_requested = args.batch is not None
    seeded_export = args.export is not None and args.seed is not None
    if args.report and not batch_requested:
        parser.error("--report requires --batch")
    if (args.seed is not None or args.split is not None) and not (batch_requested or seeded_export):
        parser.error("--seed and --split require --batch or a seeded --export")
    if batch_requested:
        if args.export or args.validate:
            parser.error("--batch is a separate operation from --export and --validate")
        try:
            report = run_batch(args.seed or 0, args.batch, args.split or "play")
        except ValueError as error:
            parser.error(str(error))
        if args.report:
            save_json(args.report, report)
            report = {key: value for key, value in report.items() if key != "orders"}
            report["report"] = str(args.report)
        print(json.dumps(report, indent=2))
        return 0
    if args.export:
        scenarios = SCENARIOS
        metadata = {}
        if seeded_export:
            split = args.split or "play"
            scenario = generate_order(args.seed, split)
            scenarios = {scenario.name: scenario}
            metadata = {"seed": args.seed, "split": split}
        replays = {name: compare(scenario, record=True) for name, scenario in scenarios.items()}
        save_json(args.export, {"version": 1, **metadata, "scenarios": replays})
        print(f"Replay saved to {args.export}")
    if args.validate:
        report = validate()
        print(json.dumps(report, indent=2))
        return int(not all(report["checks"].values()))
    if not args.export:
        from .window import open_window

        open_window()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
