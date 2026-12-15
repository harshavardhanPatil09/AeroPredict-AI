"""Endpoint-only inference. No target values enter these functions."""
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

from src.models import LifeEstimator, features
from src.preprocessing import validate
from src.temporal import TemporalRegressor, VARIANTS
from src.uncertainty import bounds, encode, restore

MODELS = Path("artifacts/models")
CONDITIONS = Path("artifacts/operating_conditions")


def last_windows(rows, count, window):
    validate(rows, count)
    batch = np.zeros((count, window, 26))
    for unit in range(1, count + 1):
        history = rows[rows[:, 0] == unit][-window:]
        batch[unit - 1, -len(history):] = history
    return batch, batch[:, :, 1] > 0


def checkpoint(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict_single(batch, mask, cfg):
    with np.load("artifacts/scaler.npz") as scale:
        np.testing.assert_array_equal(scale["sensors"], cfg["sensors"])
        values = (batch[:, :, scale["sensors"] + 4] - scale["mean"]) / scale["std"]
    values[~mask] = 0
    x = torch.from_numpy(values.astype("float32"))
    m = torch.from_numpy(mask)
    channels = x.shape[-1]
    tree = xgb.Booster({"nthread": 2})
    tree.load_model(MODELS / "xgboost.json")
    matrix = xgb.DMatrix(features(x.numpy(), mask), nthread=2)
    results = {"XGBoost": tree.predict(matrix).clip(0)}
    lstm = checkpoint(LifeEstimator(channels), MODELS / "lstm.pt")
    results["LSTM"] = lstm(x, m).numpy()
    for name, variant in VARIANTS.items():
        model = checkpoint(TemporalRegressor(channels, variant), MODELS / f"{variant}.pt")
        results[name] = model(x, m).numpy()
    model, meta = restore()
    for key in ("sensors", "window", "cap"):
        if meta[key] != cfg[key]:
            raise ValueError(f"Calibration configuration mismatch: {key}")
    raw = model(encode(x, m), m).numpy()
    interval = bounds(raw, meta["margin"], meta["cap"])
    results["Quantile GRU"] = interval[:, 1]
    return results, interval


@torch.no_grad()
def predict_multi(batch, mask, cfg):
    results = {}
    for name in ("global", "regime", "whitened"):
        with np.load(CONDITIONS / f"{name}.npz") as s:
            np.testing.assert_array_equal(s["sensors"], cfg["sensors"])
            settings = (batch[:, :, 2:5] - s["mu"]) / s["sd"]
            groups = 0
            if name == "regime":
                distance = ((settings[:, :, None, :] - s["centers"]) ** 2).sum(-1)
                groups = distance.argmin(-1)
            readings = batch[:, :, s["sensors"] + 4]
            values = (readings - s["means"][groups]) / s["scales"][groups]
            if name == "whitened":
                values = values @ s["zca"]
        values[~mask] = 0
        net = TemporalRegressor(values.shape[-1], "attention", 3)
        model = checkpoint(net, CONDITIONS / f"{name}.pt")
        results[name] = model(torch.tensor(values, dtype=torch.float32), torch.from_numpy(mask),
                              torch.tensor(settings[:, -1], dtype=torch.float32)).numpy()
    return results, None
