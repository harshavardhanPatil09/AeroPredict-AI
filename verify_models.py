"""Replay validation checkpoints without retraining or replacing reports."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.checkpoints import load_checkpoint
from src.evaluation import metrics, hybrid_metrics
from src.data_loading import load_development

from backend.inference import replay
from src.datasets import load, matrix, OUT, predict, tensors
from src.config import BASE, EXPERIMENTS, dataset
from src.experiment_data import windows
from src.training import infer, predict_hybrid
from src.temporal import VARIANTS
from study_conditions import ROOT, examples, nearest


def check(path, variant, batch, reference, curve):
    *inputs, target = batch
    model, _ = load_checkpoint(variant, path, inputs[0].shape[-1], context_size=3 if len(inputs) == 3 else 0)
    pred = infer(model, inputs)
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError(f"Invalid predictions in {path}")
    np.testing.assert_allclose(pred, reference, rtol=0, atol=0.0001)
    score = metrics(target, pred)
    rmse = score["RMSE"]
    np.testing.assert_allclose(rmse, min(curve), atol=0.0001)
    print(f"{path.stem}: {len(pred)} rows | RMSE {rmse:.3f} | MAE {score['MAE']:.3f}"
          f" | range {pred.min():.2f} to {pred.max():.2f}")


def check_calibration():
    model = replay("FD001", "quantile")
    with Path("artifacts/reliability/predictions.csv").open() as stream:
        clean = [r for r in csv.DictReader(stream) if r["scenario"] == "Clean"]
    expected = {(int(r["engine"]), int(r["cycle"])): [float(r[k]) for k in ("low", "median", "high")]
                for r in clean}
    actual = {(unit, i): row for unit in model.data
              for i, row in enumerate(model.trajectory(unit), 1)}
    if actual.keys() != expected.keys() or len(clean) != len(actual):
        raise ValueError("Calibrated engine or cycle mismatch")
    np.testing.assert_allclose(list(actual.values()), [expected[k] for k in actual],
                               atol=1e-4, rtol=0, equal_nan=False)
    print(f"Calibrated intervals matched on {len(actual)} cycles.")


def check_experiments():
    records = {}
    for report in ("targets", "seeds", "ablation"):
        with (EXPERIMENTS / f"{report}.csv").open() as stream:
            for row in csv.DictReader(stream):
                path = EXPERIMENTS / row["subset"] / f"{row['run']}_{row['seed']}.pt"
                if path in records:
                    raise ValueError(f"Duplicate experiment: {path}")
                records[path] = row
    unmatched = records.keys() ^ set(EXPERIMENTS.glob("*/*.pt"))
    if unmatched:
        raise ValueError(f"Unmatched experiment files: {unmatched}")
    for path, row in sorted(records.items()):
        subset = row["subset"]
        model, meta = load_checkpoint("hybrid", path, subset=subset, seed=int(row["seed"]))
        params = meta["parameters"]
        multi = dataset(subset).multi_condition
        scaler = "regime.npz" if multi and params["regime"] else "global.npz"
        # Refuse missing inputs before windows() can regenerate them.
        for filename in ("splits.json", scaler):
            if not (path.parent / filename).is_file():
                raise FileNotFoundError(path.parent / filename)
        batch = windows(subset, params, "validation")
        output = predict_hybrid(model, batch)
        if not torch.isfinite(output).all() or len(output) != int(row["validation_windows"]):
            raise ValueError(f"Invalid output: {path}")
        scores = hybrid_metrics(batch[3], output, BASE["cap"], capped=params["capped"])
        for key, value in scores.items():
            np.testing.assert_allclose(value, float(row[key]), atol=1e-4, rtol=0,
                                       err_msg=f"{path}: {key}", equal_nan=False)
    print(f"Verified {len(records)} hybrid checkpoints against saved validation metrics.")


def main():
    torch.set_num_threads(4)
    val = load("validation")
    csv = OUT.parent / "predictions.csv"
    header = csv.read_text().splitlines()[0].split(",")
    rows = np.loadtxt(csv, delimiter=",", skiprows=1)
    for key in ("engine", "cycle", "rul", "capped"):
        np.testing.assert_array_equal(val[key], rows[:, header.index(key)])
    history = json.loads((OUT / "temporal_history.json").read_text())
    print("FD001")
    x, mask, _ = tensors(val)
    lstm, _ = load_checkpoint("lstm", OUT / "lstm.pt", x.size(-1))
    tree, _ = load_checkpoint("xgboost", OUT / "xgboost.json")
    for name, values in [("XGBoost", tree.predict(matrix(val)).clip(0)), ("LSTM", predict(lstm, x, mask))]:
        np.testing.assert_allclose(values, rows[:, header.index(name)], atol=1e-4, rtol=0,
                                   equal_nan=False, err_msg=name)
        print(f"{name}: {len(values)} predictions matched")
    for name, variant in VARIANTS.items():
        check(OUT / f"{variant}.pt", variant, tensors(val), rows[:, header.index(name)], history[name])

    print("FD002")
    torch.set_num_threads(2)
    cfg = BASE
    splits = json.loads((ROOT / "splits.json").read_text())
    np.testing.assert_array_equal(sorted(sum(splits.values(), [])), np.arange(1, 261))
    data = load_development("FD002")
    data = data[np.isin(data[:, 0], splits["validation"])]
    rows = np.loadtxt(ROOT / "predictions.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(data[:, :2], rows[:, :2])
    for col, name in enumerate(("global", "regime", "whitened"), 3):
        scaled = data.copy()
        with np.load(ROOT / f"{name}.npz") as s:
            scaled[:, 2:5] = (data[:, 2:5] - s["mu"]) / s["sd"]
            groups = nearest(scaled[:, 2:5], s["centers"]) if name == "regime" else 0
            idx = s["sensors"] + 4
            scaled[:, idx] = (data[:, idx] - s["means"][groups]) / s["scales"][groups]
            if name == "whitened":
                scaled[:, idx] = scaled[:, idx] @ s["zca"]
        batch = examples(scaled, cfg, 1)
        np.testing.assert_array_equal(batch[-1].numpy(), rows[:, 2])
        curve = json.loads((ROOT / f"{name}.json").read_text())
        check(ROOT / f"{name}.pt", "attention", batch, rows[:, col], curve)
    if np.mean((rows[:, 5] - rows[:, 2])**2) >= np.mean((rows[:, 3] - rows[:, 2])**2):
        raise ValueError("Whitened model failed to improve on global scaling")
    check_calibration()
    check_experiments()
    print("All checkpoint checks passed.")


if __name__ == "__main__":
    main()
