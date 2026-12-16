"""Evaluate frozen checkpoints on one final observed window per test engine."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from src.config import BASE

from src.benchmark_plot import plot_endpoints
from src.endpoints import last_windows, predict_single, predict_multi
from src.files import prepare_files
from src.evaluation import interval_metrics, metrics

OUT = Path("artifacts/benchmark")


def fingerprint():
    paths = [Path(p) for p in ("artifacts/scaler.npz", "artifacts/models/xgboost.json",
             "artifacts/reliability/calibration.json", "configs/fd001.json")]
    paths.extend(Path("artifacts").rglob("*.pt"))
    paths.extend(Path("artifacts/operating_conditions").glob("*.npz"))
    paths.extend(Path("data/raw").glob("*.txt"))
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def references(path, n):
    y = np.loadtxt(path, ndmin=2)
    if y.shape != (n, 1) or not np.isfinite(y).all() or (y < 0).any() or (y % 1).any():
        raise ValueError("Expected one nonnegative integer per engine in ascending ID order")
    return y[:, 0].astype(int)


def evaluate(subset, count, predictor, cfg, raw, report):
    rows = np.loadtxt(raw / f"test_{subset}.txt")
    batch, mask = last_windows(rows, count, cfg["window"])
    forecasts, interval = predictor(batch, mask, cfg)
    for name, pred in forecasts.items():
        if pred.shape != (count,) or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"Invalid predictions: {name}")
    # Load the endpoint references only after all prediction calls have returned.
    y = references(raw / f"RUL_{subset}.txt", count)
    capped = np.minimum(y, cfg["cap"])
    near = y <= 30
    report.extend(["", f"## {subset}", "",
                   f"{count} engines, {len(rows):,} observed cycles, {(~mask.all(1)).sum()} padded histories.",
                   f"{near.sum()} engines have at most 30 remaining cycles. {(y > cfg['cap']).sum()} exceed the cap.",
                   "", "| Target | Model | RMSE | MAE | Bias | PHM sum | MAE at RUL <=30 |",
                   "|---|---|---:|---:|---:|---:|---:|"])
    for target, actual in [("Full", y), ("Capped", capped)]:
        for name, pred in forecasts.items():
            score = metrics(actual, pred)
            close = np.abs(pred[near] - y[near]).mean()
            report.append(f"| {target} | {name} | {score['RMSE']:.2f} | {score['MAE']:.2f} | "
                          f"{score['Bias']:+.2f} | {score['PHM']:,.2f} | {close:.2f} |")
    columns = dict(engine=np.arange(1, count+1), cycle=batch[:, -1, 1].astype(int),
                   actual=y, capped=capped, **forecasts)
    if interval is not None:
        if not np.isfinite(interval).all() or (np.diff(interval, axis=1) < 0).any():
            raise ValueError("Invalid intervals")
        low, _, high = interval.T
        columns.update(lower=low, upper=high)
        interval_score = interval_metrics(capped, low, high)
        hits = interval_score["hits"]
        report.extend(["", f"Nominal 90% interval for capped RUL: {hits}/{count} covered "
                       f"({hits/count:.1%}), mean width {interval_score['width']:.2f} cycles.",
                       "Calibration used random cycles from complete histories. Test truncation may differ."])
    with (OUT / f"{subset}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*(v.tolist() for v in columns.values()), strict=True))


def main():
    torch.set_num_threads(2)
    cfg = BASE
    raw = prepare_files()
    prepare_files("configs/fd002_checksums.json")
    prepare_files("configs/test_checksums.json")
    hashes = fingerprint()
    OUT.mkdir(parents=True, exist_ok=True)
    report = ["# AeroPredict | C-MAPSS test endpoints", "",
              "One prediction per truncated test engine from the final observed window. Frozen checkpoints.",
              "Full scores use the supplied remaining cycles. Capped scores limit only the references to 125 cycles.",
              "RMSE, MAE and signed bias are in cycles. Positive bias means overestimation.",
              "PHM sums asymmetric penalties. Compare models within one subset and target.",
              "FD002 rows compare scaling methods with the same context-aware CNN-GRU architecture."]
    evaluate("FD001", 100, predict_single, cfg, raw, report)
    evaluate("FD002", 259, predict_multi, cfg, raw, report)
    if fingerprint() != hashes:
        raise RuntimeError("Inputs changed during evaluation")
    (OUT / "inputs.json").write_text(json.dumps(hashes, indent=2))
    text = chr(10).join(report)
    (OUT / "results.md").write_text(text, encoding="utf-8")
    plot_endpoints(OUT)
    print(text)


if __name__ == "__main__":
    main()
