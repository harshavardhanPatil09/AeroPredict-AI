"""One entry point for AeroPredict model workflows. Run python pipeline.py --help."""
import argparse
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.config import BASE, DATASETS, PROJECT


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return number


def parser():
    root = argparse.ArgumentParser(description="AeroPredict model pipeline")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show compatible models for each dataset")
    commands.add_parser("prepare", help="fetch missing development data and prepare FD001 windows")
    commands.add_parser("verify", help="check saved models against reference predictions")
    commands.add_parser("test", help="run automated tests")
    for name, description in [
        ("train", "train and save in a new directory"),
        ("run", "train, reload and evaluate a new checkpoint"),
        ("evaluate", "score a model on validation engines"),
        ("compare", "compare compatible models against the same target"),
        ("predict", "predict the last cycle of one engine CSV"),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--dataset", type=str.upper, choices=DATASETS, default="FD001")
        if name != "compare":
            cmd.add_argument("--model", required=True, type=str.lower, help="see pipeline.py list")
            cmd.add_argument("--seed", type=int, default=BASE["seed"],
                             help="training seed or expected hybrid checkpoint seed")
        if name in ("train", "run"):
            cmd.add_argument("--epochs", type=positive, help="maximum epochs or XGBoost rounds")
            cmd.add_argument("--output", type=Path, help="new directory (default: unique artifacts/runs folder)")
        if name in ("evaluate", "predict"):
            cmd.add_argument("--checkpoint", type=Path, help="use a custom checkpoint instead of the saved model")
        if name in ("evaluate", "compare", "run"):
            cmd.add_argument("--target", choices=["capped", "full"],
                             help="comparison reference (default: model target, capped for compare)")
        if name == "predict":
            cmd.add_argument("--input", type=Path, required=True, help="CSV in the dashboard sample format")
    return root


def dispatch(args):
    from src import workflows as flow
    if args.command == "list":
        return {d: flow.supported(d) for d in DATASETS}
    if args.command == "prepare":
        return flow.prepare_data()
    subset = args.dataset
    choices = flow.supported(subset)
    if args.command == "compare":
        return [flow.evaluate(name, subset, BASE["seed"], target=args.target or "capped")
                for name in choices]
    if args.model not in choices:
        raise ValueError(f"{subset} supports {', '.join(choices)}")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Use a seed from 0 through 4294967295")
    key = args.model, subset, args.seed
    if args.command == "predict":
        return flow.predict_csv(*key, args.checkpoint, args.input)
    if args.command == "evaluate":
        return flow.evaluate(*key, args.checkpoint, args.target)
    result = flow.train(*key, args.epochs, args.output)
    if args.command == "run":
        saved = Path(result["checkpoint"])
        result["validation"] = flow.evaluate(*key, saved, args.target)
        flow.write_json(saved.parent / "evaluation.json", result["validation"])
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    for key in ("input", "output", "checkpoint"):
        path = getattr(args, key, None)
        if path is not None:
            setattr(args, key, path.expanduser().resolve())
    previous = Path.cwd()
    try:
        os.chdir(PROJECT)
        if args.command == "test":
            suite = unittest.defaultTestLoader.discover("tests")
            return int(not unittest.TextTestRunner().run(suite).wasSuccessful())
        if args.command == "verify":
            from scripts import verify_models
            verify_models.main()
            return 0
        import torch
        torch.set_num_threads(2)
        with redirect_stdout(sys.stderr):
            result = dispatch(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, AssertionError) as exc:
        print(f"AeroPredict: {exc}", file=sys.stderr)
        return 1
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    sys.exit(main())
