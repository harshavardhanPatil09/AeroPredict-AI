"""Paired ablations and three-seed development runs with fixed engine splits."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch

from scripts.optimize_models import write_csv
from src.experiment_data import ROOT, CFG, development_files
from src.experiments import train


def comparisons():
    # Change one switch relative to the standard reference unless noted.
    return [
        ("FD001", "reference", {}),
        ("FD001", "full_target", {"capped": False}),
        ("FD001", "short", {"window": 15}),
        ("FD001", "long", {"window": 50}),
        ("FD001", "all_channels", {"all_sensors": True}),
        ("FD001", "sensor_dropout", {"sensor_dropout": True}),
        ("FD001", "no_attention", {"attention": False}),
        ("FD001", "no_skip", {"residual": False}),
        ("FD001", "single_scale", {"multiscale": False}),
        ("FD001", "gru_only", {"filters": 0, "attention": False, "residual": False}),
        ("FD001", "cnn_gru", {"attention": False, "residual": False}),
        ("FD002", "reference", {}),
        ("FD002", "global", {"regime": False}),
        ("FD002", "no_context", {"context": False})
    ]


def repeat(subset):
    torch.set_num_threads(1)
    chosen = json.loads((ROOT / "best_parameters.json").read_text())
    rows = []
    for seed in CFG["seeds"]:
        rows.append(train(subset, chosen, seed, "selected"))
        write_csv(ROOT / subset / "seeds.csv", rows)
    return rows


def compare_targets(subset):
    torch.set_num_threads(1)
    rows = []
    for seed in CFG["seeds"]:
        for capped in (True, False):
            params = {**CFG["base"], "capped": capped}
            rows.append(train(subset, params, seed, "cap" if capped else "full"))
            write_csv(ROOT / subset / "targets.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["ablation", "seeds", "targets"])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    development_files()
    if args.study == "ablation":
        jobs = [(s, {**CFG["base"], **p}, 42, name) for s,name,p in comparisons()]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            worker = repeat if args.study == "seeds" else compare_targets
            groups = pool.map(worker, CFG["subsets"])
            write_csv(ROOT / f"{args.study}.csv", [row for group in groups for row in group])
        return
    results = []
    for job in jobs:
        results.append(train(*job))
        write_csv(ROOT / f"{args.study}.csv", results)


if __name__ == "__main__":
    main()
