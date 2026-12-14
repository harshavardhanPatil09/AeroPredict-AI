"""Replay validation checkpoints without retraining or replacing reports."""
import json
from pathlib import Path

import numpy as np
import torch

from src.datasets import load, OUT, tensors
from src.temporal import TemporalRegressor, VARIANTS
from study_conditions import ROOT, examples, nearest
from train_temporal import infer


def check(path, variant, batch, reference, curve):
    *inputs, target = batch
    model = TemporalRegressor(inputs[0].shape[-1], variant, 3 if len(inputs) == 3 else 0)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    pred = infer(model, inputs)
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError(f"Invalid predictions in {path}")
    np.testing.assert_allclose(pred, reference, rtol=0, atol=0.0001)
    error = pred.astype(float) - target.numpy()
    rmse = np.sqrt(np.mean(error ** 2))
    np.testing.assert_allclose(rmse, min(curve), atol=0.0001)
    print(f"{path.stem}: {len(pred)} rows | RMSE {rmse:.3f} | MAE {np.abs(error).mean():.3f}"
          f" | range {pred.min():.2f} to {pred.max():.2f}")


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
    for name, variant in VARIANTS.items():
        check(OUT / f"{variant}.pt", variant, tensors(val), rows[:, header.index(name)], history[name])

    print("FD002")
    torch.set_num_threads(2)
    cfg = json.loads(Path("configs/fd001.json").read_text())
    splits = json.loads((ROOT / "splits.json").read_text())
    np.testing.assert_array_equal(sorted(sum(splits.values(), [])), np.arange(1, 261))
    data = np.loadtxt("data/raw/train_FD002.txt")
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
    print("All six checkpoints reproduced the saved validation predictions.")


if __name__ == "__main__":
    main()
