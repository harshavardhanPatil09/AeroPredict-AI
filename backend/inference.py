"""Local FD001 inference. Each prediction uses one causal sensor window."""
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from explain_prediction import integrated_gradients
from src.models import metrics
from src.uncertainty import ROOT, bounds, encode, load_split, restore

torch.set_num_threads(2)
model, config = restore()
version = "quantile-gru-" + hashlib.sha256((ROOT / "quantiles.pt").read_bytes()).hexdigest()[:10]
sensors = config["sensors"]
data = load_split("validation")
indices = {int(i): np.flatnonzero(data["engine"] == i) for i in np.unique(data["engine"])}
with np.load("artifacts/scaler.npz") as scaler:
    np.testing.assert_array_equal(sensors, scaler["sensors"])


def inputs(unit, fault):
    rows = indices[unit]
    x = torch.from_numpy(data["X"][rows])
    mask = torch.from_numpy(data["mask"][rows])
    if fault:
        x[:, :, sensors.index(fault)] = torch.nan
    return x, mask


@lru_cache(maxsize=64)
@torch.no_grad()
def trajectory(unit, fault=0):
    x, mask = inputs(unit, fault)
    pred = model(encode(x, mask), mask).numpy()
    return bounds(pred, config["margin"], config["cap"]).round(4).tolist()


def frame(unit, cycle, fault):
    low, median, high = trajectory(unit, fault)[cycle-1]
    row = indices[unit][cycle-1]
    readings = data["X"][row, -1].tolist()
    if fault:
        readings[sensors.index(fault)] = None
    return dict(unit=unit, cycle=cycle, low=low, median=median, high=high,
                readings=readings, settings=data["settings"][row].tolist(), fault=fault)


@lru_cache(maxsize=128)
def explain(unit, cycle, fault):
    x, mask = inputs(unit, 0)
    x, mask = x[cycle-1:cycle], mask[cycle-1:cycle]
    if fault:
        # Hold the unavailable channel fixed throughout the integration path.
        x[:, :, sensors.index(fault)] = torch.nan
    attr = integrated_gradients(model, x, mask)
    return torch.nan_to_num(attr).sum(0).tolist()


@lru_cache
def comparisons():
    with Path("artifacts/predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r["capped"]) for r in rows])
    result = {name: metrics(y, np.array([float(r[name]) for r in rows]))
              for name in list(rows[0])[4:]}
    result["Quantile GRU"] = metrics(data["capped"], np.concatenate(
        [np.array(trajectory(u))[:, 1] for u in indices]))
    return result
