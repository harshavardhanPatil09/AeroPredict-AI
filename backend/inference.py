"""Local, deterministic replay of validation engines. No target labels enter inference."""
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.checkpoints import load_checkpoint
from src.config import BASE, DATASETS, EXPERIMENTS, dataset as dataset_config
from src.data_loading import load_development
from src.preprocessing import engine_split
from src.evaluation import metrics
from src.uncertainty import ROOT, bounds, encode, restore

torch.set_num_threads(2)
SCENARIOS = {0: "Clean", -1: "Random loss 10%", -2: "Random loss 30%",
             -3: "10 cycles offline per 50", -4: "Noise (0.2 SD)"}
sensors = BASE["sensors"]


@lru_cache(maxsize=4)
def recordings(dataset):
    expected = engine_split(dataset)
    folder = EXPERIMENTS / dataset
    parts = json.loads((folder / "splits.json").read_text())
    if parts != expected:
        raise ValueError(f"Saved {dataset} split differs from configuration")
    units = parts["validation"]
    rows = load_development(dataset)
    rows = rows[np.isin(rows[:, 0], units)]
    values, context = normalize(dataset, rows)
    return {u: (values[rows[:, 0] == u], context[rows[:, 0] == u].astype("float32"))
            for u in units}


def normalize(dataset, rows):
    folder = EXPERIMENTS / dataset
    multi = dataset_config(dataset).multi_condition
    with np.load(folder / ("regime.npz" if multi else "global.npz")) as s:
        context = (rows[:, 2:5] - s["mu"]) / np.where(s["sd"] < 1e-8, 1, s["sd"])
        groups = ((context[:, None] - s["centers"])**2).sum(2).argmin(1)
        values = (rows[:, 5:] - s["means"][groups]) / s["scales"][groups]
    values = values[:, np.array(sensors)-1].astype("float32")
    return values, context.astype('float32')


def disturb(values, unit, fault):
    x = values.copy()
    rng = np.random.default_rng(1000 + unit)
    if fault > 0:
        x[:, sensors.index(fault)] = np.nan
    elif fault in (-1, -2):
        x[rng.random(x.shape) < (.1 if fault == -1 else .3)] = np.nan
    elif fault == -3:
        x[np.arange(len(x)) % 50 >= 40] = np.nan
    elif fault == -4:
        x += rng.normal(0, .2, x.shape)
    return x


class Replay:
    def __init__(self, dataset, variant):
        self.dataset, self.variant = dataset, variant
        self.data = recordings(dataset)
        self.calibrated = variant == "quantile"
        self.cap = None if variant == "full" else BASE["cap"]
        if self.calibrated:
            self.model, meta = restore()
            self.window, self.margin = meta["window"], meta["margin"]
            path = ROOT / "quantiles.pt"
        else:
            path = EXPERIMENTS / dataset / f"{variant}_42.pt"
            self.model, meta = load_checkpoint("hybrid", path, subset=dataset, seed=42)
            p = meta["parameters"]
            if (p["capped"] != (self.cap is not None) or p["all_sensors"]
                    or (dataset_config(dataset).multi_condition and not p["regime"])):
                raise ValueError("Hybrid target or scaling differs from dashboard settings")
            self.window = p["window"]
        self.version = f"{variant}-" + hashlib.sha256(path.read_bytes()).hexdigest()[:10]

    def inputs(self, unit, fault, cycle=None):
        values, context = self.data[unit]
        readings = disturb(values, unit, fault)
        return self.windows(readings, context, cycle)

    def windows(self, readings, context, cycle=None):
        t = np.arange(len(readings)) if cycle is None else np.array([cycle-1])
        step = np.arange(self.window)
        if self.calibrated:
            idx = t[:, None] + step - self.window + 1
            mask = idx >= 0
        else:
            idx = np.maximum(t[:, None] - self.window + 1, 0) + step
            mask = idx <= t[:, None]
        x = readings[np.where(mask, idx, 0)]
        x[~mask] = 0
        return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(context[t])

    @lru_cache(maxsize=256)
    @torch.no_grad()
    def trajectory(self, unit, fault=0):
        return self.predict(*self.inputs(unit, fault))

    @torch.no_grad()
    def predict(self, x, mask, context):
        if self.calibrated:
            raw = self.model(encode(x, mask), mask).numpy()
            return bounds(raw, self.margin, self.cap).tolist()
        point = self.model(torch.nan_to_num(x), mask, context)[:, 0].tolist()
        return [[None, v, None] for v in point]

    @lru_cache(maxsize=128)
    def readings(self, unit, fault):
        values = disturb(self.data[unit][0], unit, fault)
        return [[v if np.isfinite(v) else None for v in row] for row in values.tolist()]

    def frame(self, unit, cycle, fault):
        low, median, high = self.trajectory(unit, fault)[cycle-1]
        return dict(unit=unit, cycle=cycle, low=low, median=median, high=high,
                    readings=self.readings(unit, fault)[cycle-1], fault=fault,
                    settings=self.data[unit][1][cycle-1].tolist(),
                    dataset=self.dataset, variant=self.variant, version=self.version)

    @lru_cache(maxsize=128)
    def explain(self, unit, cycle, fault):
        x, mask, context = self.inputs(unit, fault, cycle)
        return self.attribute(x, mask, context)

    def attribute(self, x, mask, context):
        # Keep gaps fixed along the path from standardized zero to observation.
        steps = 256
        alpha = (torch.arange(steps) + .5) / steps
        path = (x.nan_to_num() * alpha[:, None, None]).requires_grad_()
        masks = mask.expand(steps, -1)
        if self.calibrated:
            output = self.model(encode(path, masks, x.isnan()), masks)[:, 1]
        else:
            output = self.model(path, masks, context.expand(steps, -1))[:, 0]
        grad, = torch.autograd.grad(output.sum(), path)
        return (x[0].nan_to_num() * grad.mean(0)).sum(0).tolist()


@lru_cache(maxsize=9)
def replay(dataset, variant):
    return Replay(dataset, variant)


@lru_cache
def comparisons(dataset="FD001", target="capped"):
    result = {}
    records = recordings(dataset)
    y = np.concatenate([np.arange(len(x)-1, -1, -1) for x, _ in records.values()])
    if target == "capped":
        y = np.minimum(y, BASE["cap"])
    if dataset == "FD001":
        with Path("artifacts/predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        np.testing.assert_array_equal(y, [int(r["capped" if target == "capped" else "rul"]) for r in rows])
        result = {name: metrics(y, np.array([float(r[name]) for r in rows]))
                  for name in list(rows[0])[4:]}
    for kind, name in [("selected", "Hybrid · capped"), ("full", "Hybrid · full"), ("quantile", "Quantile GRU")]:
        if kind == "quantile" and dataset != "FD001":
            continue
        model = replay(dataset, kind)
        pred = np.concatenate([np.array(model.trajectory(u))[:, 1].astype(float) for u in records])
        result[name] = metrics(y, pred)
    return result
