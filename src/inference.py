"""Prediction with saved weights, independent of HTTP, training and target labels."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.checkpoints import load_checkpoint
from src.config import BASE, EXPERIMENTS, PROJECT, dataset
from src.data_loading import normalize
from src.models import features
from src.uncertainty import bounds, encode

HYBRIDS = {"hybrid": "selected", "hybrid_full": "full"}
BASELINES = ("xgboost", "lstm", "gru", "cnn_gru", "attention", "quantile")


def supported(subset):
    dataset(subset)
    return (*BASELINES, *HYBRIDS) if subset == "FD001" else tuple(HYBRIDS)


def default_path(name, subset, seed):
    if name in HYBRIDS:
        return EXPERIMENTS / subset / f"{HYBRIDS[name]}_{seed}.pt"
    if name == "quantile":
        return PROJECT / "artifacts/reliability/quantiles.pt"
    return PROJECT / "artifacts/models" / ("xgboost.json" if name == "xgboost" else f"{name}.pt")


class Predictor:
    """One model and its training-time input conventions. Cycles start at one."""

    def __init__(self, name, subset, *, seed=None, path=None):
        if name not in supported(subset):
            raise ValueError(f"Unsupported model {name} for {subset}")
        seed = BASE["seed"] if seed is None else seed
        path = Path(path) if path is not None else default_path(name, subset, seed)
        self.name, self.dataset = name, subset
        self.variant = HYBRIDS.get(name, name)
        self.hybrid = name in HYBRIDS
        self.calibrated = name == "quantile"
        self.cap = None if name == "hybrid_full" else BASE["cap"]
        if self.hybrid:
            self.model, meta = load_checkpoint("hybrid", path, subset=subset, seed=seed)
            p = meta["parameters"]
            if (p["capped"] != (self.cap is not None) or p["all_sensors"]
                    or (dataset(subset).multi_condition and not p["regime"])):
                raise ValueError("Checkpoint target or preprocessing differs from the selected model")
            self.window = p["window"]
        else:
            self.model, meta = load_checkpoint(name, path, len(BASE["sensors"]))
            self.window = BASE["window"]
            if self.calibrated:
                self.margin = meta["margin"]
            else:
                with np.load(PROJECT / "artifacts/scaler.npz") as scale:
                    if not np.array_equal(scale["sensors"], BASE["sensors"]):
                        raise ValueError("Incompatible FD001 sensor order")
                    self.mean, self.std = scale["mean"], scale["std"]
        self.version = f"{self.variant}-" + hashlib.sha256(path.read_bytes()).hexdigest()[:10]

    def normalize(self, rows):
        if self.hybrid or self.calibrated:
            return normalize(self.dataset, rows)
        values = (rows[:, np.array(BASE["sensors"]) + 4] - self.mean) / self.std
        return values.astype("float32"), None

    def from_rows(self, rows, *, explain=False):
        readings, context = self.normalize(rows)
        history = self.predict(*self.windows(readings, context))
        result = dict(unit=int(rows[0, 0]), history=history)
        if explain:
            result["impacts"] = self.attribute(*self.windows(readings, context, len(rows)))
        result["version"] = self.version
        return result

    def windows(self, readings, context, cycle=None):
        if not len(readings) or (cycle is not None and not 1 <= cycle <= len(readings)):
            raise ValueError("Cycle outside the observed history")
        t = np.arange(len(readings)) if cycle is None else np.array([cycle-1])
        step = np.arange(self.window)
        if not self.hybrid:
            idx = t[:, None] + step - self.window + 1
            mask = idx >= 0
        else:
            idx = np.maximum(t[:, None] - self.window + 1, 0) + step
            mask = idx <= t[:, None]
        x = readings[np.where(mask, idx, 0)]
        x[~mask] = 0
        return torch.from_numpy(x), torch.from_numpy(mask), None if context is None else torch.from_numpy(context[t])

    @torch.no_grad()
    def predict(self, x, mask, context=None):
        """Emit [low, estimate, high] for every input window in chronological order."""
        if self.calibrated:
            raw = self.model(encode(x, mask), mask).numpy()
            return bounds(raw, self.margin, self.cap).tolist()
        if self.hybrid:
            point = self.model(torch.nan_to_num(x), mask, context)[:, 0].tolist()
        elif self.name == "xgboost":
            import xgboost as xgb
            matrix = xgb.DMatrix(features(x.numpy(), mask.numpy()), nthread=2)
            point = self.model.predict(matrix).clip(0).tolist()
        else:
            point = self.model(x, mask).tolist()
        return [[None, v, None] for v in point]

    def attribute(self, x, mask, context):
        if not (self.hybrid or self.calibrated):
            raise ValueError("Attributions are available for dashboard models only")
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
