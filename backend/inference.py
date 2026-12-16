"""Dashboard replay, simulated faults and cached validation comparisons."""
from functools import lru_cache

import numpy as np
import torch

from src.config import BASE, DATASETS, EXPERIMENTS
from src.data_loading import recordings
from src.evaluation import validation_scores
from src.inference import HYBRIDS, Predictor
from src.temporal import VARIANTS

DASHBOARD_MODELS = {"quantile": "quantile", **{v: k for k, v in HYBRIDS.items()}}
torch.set_num_threads(2)
SCENARIOS = {0: "Clean", -1: "Random loss 10%", -2: "Random loss 30%",
             -3: "10 cycles offline per 50", -4: "Noise (0.2 SD)"}
sensors = BASE["sensors"]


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


class Replay(Predictor):
    def __init__(self, dataset, variant):
        if variant not in DASHBOARD_MODELS:
            raise ValueError("Unknown replay variant")
        super().__init__(DASHBOARD_MODELS[variant], dataset)
        self.data = recordings(dataset)

    def inputs(self, unit, fault, cycle=None):
        values, context = self.data[unit]
        readings = disturb(values, unit, fault)
        return self.windows(readings, context, cycle)

    @lru_cache(maxsize=256)
    @torch.no_grad()
    def trajectory(self, unit, fault=0):
        return self.predict(*self.inputs(unit, fault))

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


@lru_cache(maxsize=9)
def replay(dataset, variant):
    return Replay(dataset, variant)


@lru_cache
def comparisons(dataset="FD001", target="capped"):
    result = {}
    if dataset == "FD001":
        for label, name in {"XGBoost": "xgboost", "LSTM": "lstm", **VARIANTS}.items():
            result[label] = validation_scores(Predictor(name, dataset), target)
    for variant, label in [("selected", "Hybrid · capped"), ("full", "Hybrid · full"),
                           ("quantile", "Quantile GRU")]:
        if variant != "quantile" or dataset == "FD001":
            result[label] = validation_scores(replay(dataset, variant), target)
    return result
