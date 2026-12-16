"""Shared training mechanics. Family-specific objectives select the appropriate weights."""
import copy
import math
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch

from src.checkpoints import save_checkpoint
from src.config import BASE, CFG
from src.model_factory import build_model
from src.evaluation import metrics
from src.temporal import VARIANTS
from src.uncertainty import correction, encode, endpoints, load_split, pinball


@dataclass
class TrainingResult:
    model: object
    history: list[float]
    selected_epoch: int
    metric: str


def fit_network(model, size, batch_loss, *, epochs, batch_size, lr, validation=None,
                patience=None, clip=None, cosine=False, generator=None, checkpoint=None):
    """Minimize validation RMSE, or keep the final epoch for fixed-length calibration."""
    if min(size, epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Training requires examples, epochs, a batch size and a positive learning rate")
    if patience is not None and (patience < 1 or validation is None):
        raise ValueError("Early stopping requires validation and positive patience")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*.1)
                 if cosine else None)
    history = []
    selected, best, weights = 0, math.inf, None
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.
        for idx in torch.randperm(size, generator=generator).split(batch_size):
            optimizer.zero_grad()
            loss = batch_loss(model, idx)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(idx)
        if scheduler is not None:
            scheduler.step()
        model.eval()
        with torch.no_grad():
            score = float(validation(model)) if validation else total / size
        if not math.isfinite(score):
            raise ValueError("Non-finite training or validation score")
        history.append(score)
        if checkpoint is not None:
            print(checkpoint.stem, epoch, round(score, 3), flush=True)
        if validation is None or score < best:
            selected, best = epoch, score
            if validation is not None:
                weights = copy.deepcopy(model.state_dict())
            if checkpoint is not None:
                save_checkpoint(checkpoint, model)
        elif patience is not None and epoch - selected >= patience:
            break
    if weights is not None:
        model.load_state_dict(weights)
    return TrainingResult(model, history, selected, "validation_rmse" if validation else "training_loss")


@torch.no_grad()
def infer(model, inputs):
    model.eval()
    return torch.cat([model(*(v[i:i+256] for v in inputs))
                      for i in range(0, len(inputs[0]), 256)]).numpy()


def fit_regressor(name, train, val, *, seed, checkpoint=None, epochs=100):
    """LSTM and temporal variants use the same capped regression objective."""
    if name not in ("lstm", *VARIANTS.values()):
        raise ValueError(f"Unsupported point regressor: {name}")
    torch.manual_seed(seed)
    *inputs, target = train
    context = inputs[2].size(-1) if len(inputs) == 3 else 0
    model = build_model(name, inputs[0].size(-1), context_size=context)

    def loss(net, idx):
        pred = net(*(v[idx] for v in inputs))
        return torch.nn.functional.mse_loss(pred, target[idx].float())

    def score(net):
        return metrics(val[-1].numpy(), infer(net, val[:-1]))["RMSE"]

    return fit_network(model, len(target), loss, epochs=epochs, batch_size=64, lr=.001,
                       validation=score, patience=7, checkpoint=checkpoint)


def fit_tree(train, validation, *, seed, rounds=500):
    """XGBoost builds its own booster and counts boosting rounds as epochs."""
    import xgboost as xgb
    from src.datasets import matrix

    history = {}
    model = xgb.train({"objective": "reg:squarederror", "max_depth": 5, "eta": .05,
                       "tree_method": "hist", "nthread": 4, "seed": seed},
                      matrix(train), rounds, evals=[(matrix(validation), "validation")],
                      early_stopping_rounds=25, evals_result=history, verbose_eval=50)
    selected = model.best_iteration + 1
    return TrainingResult(model[:selected], history["validation"]["rmse"], selected, "validation_rmse")


def augment(x, mask):
    n, steps, channels = x.shape
    mode = torch.rand(n, 1, 1)
    random_loss = torch.rand_like(x) < torch.rand(n, 1, 1) * .35
    channel = torch.arange(channels) == torch.randint(channels, (n, 1, 1))
    start = torch.randint(steps, (n, 1, 1))
    block = (torch.arange(steps)[None, :, None] - start).abs() <= 4
    missing = ((mode < .25) & random_loss) | ((mode >= .25) & (mode < .45) & channel)
    missing |= (mode >= .45) & (mode < .55) & block
    noisy = x + ((mode >= .55) & (mode < .65)) * .15 * torch.randn_like(x)
    return encode(noisy, mask, missing)


def fit_quantile(train, cfg, epochs=16):
    torch.manual_seed(cfg["seed"])
    x, mask, y = [torch.from_numpy(train[k]) for k in ("X", "mask", "capped")]
    model = build_model("quantile", x.size(-1), cap=cfg["cap"])

    def loss(net, idx):
        pred = net(augment(x[idx], mask[idx]), mask[idx])
        return pinball(pred, y[idx])

    return fit_network(model, len(x), loss, epochs=epochs, batch_size=128, lr=.002, clip=2.)


@torch.no_grad()
def predict_hybrid(model, batch):
    model.eval()
    return torch.cat([model(*(a[i:i+512] for a in batch[:3])) for i in range(0, len(batch[0]), 512)])


def fit_hybrid(subset, p, seed, training, val, epochs):
    torch.manual_seed(seed)
    x, mask, settings, y, _ = training
    target = y.clamp(max=BASE["cap"]) if p["capped"] else y
    model = build_model("hybrid", x.size(-1), params=p, subset=subset)

    def loss(net, idx):
        xb = x[idx]
        if p["sensor_dropout"]:
            xb = xb.masked_fill(torch.rand(len(idx), 1, x.size(2)) < .12, 0)
        out = net(xb, mask[idx], settings[idx])
        return ((out[:, 0]-target[idx])/100).square().mean() + .25*pinball(out[:, 1:], target[idx])/100

    def score(net):
        # Select against full life for both training targets.
        return (predict_hybrid(net, val)[:, 0]-val[3]).square().mean().sqrt().item()

    return fit_network(model, len(x), loss, epochs=epochs, batch_size=p["batch"], lr=p["lr"],
                       validation=score, patience=CFG["patience"], clip=2., cosine=True,
                       generator=torch.Generator().manual_seed(seed))


def fit_model(name, train, validation=None, *, seed=None, epochs=None, checkpoint=None,
              subset=None, params=None):
    """Fit in memory by default. Only point regressors support a best-weights path."""
    seed = BASE["seed"] if seed is None else seed
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError("Expected a positive epoch or boosting-round count")
    if name not in ("lstm", *VARIANTS.values(), "hybrid", "quantile", "xgboost"):
        raise ValueError(f"Unknown model: {name}")
    if name != "hybrid" and (subset is not None or params is not None):
        raise ValueError("Only hybrid training accepts experiment settings")
    if name in ("quantile", "xgboost", "hybrid") and checkpoint is not None:
        raise ValueError("Save this family through its training script")
    if name == "quantile":
        if validation is not None:
            raise ValueError("Quantile training keeps calibration data separate")
        return fit_quantile(train, dict(BASE, seed=seed), epochs or 16)
    if validation is None:
        raise ValueError("A validation batch is required")
    if name == "xgboost":
        return fit_tree(train, validation, seed=seed, rounds=epochs or 500)
    if name == "hybrid":
        if params is None or subset is None:
            raise ValueError("Hybrid training requires a dataset and parameters")
        return fit_hybrid(subset, params, seed, train, validation, epochs or CFG["epochs"])
    return fit_regressor(name, train, validation, seed=seed, checkpoint=checkpoint, epochs=epochs or 100)


def train_calibrated(seed, epochs=None):
    torch.set_num_threads(2)
    cfg = dict(BASE, seed=seed)

    train, cal = load_split("train"), load_split("calibration")
    split = json.loads(Path("data/splits/fd001.json").read_text())
    ids = sum(split.values(), [])
    if len(set(ids)) != len(ids):
        raise ValueError("Overlapping engines")
    for name, data in [("train", train), ("calibration", cal)]:
        np.testing.assert_array_equal(np.unique(data["engine"]), split[name])
        np.testing.assert_array_equal(data["capped"], np.minimum(cfg["cap"], data["rul"]))
    with np.load("artifacts/scaler.npz") as scaler:
        np.testing.assert_array_equal(scaler["sensors"], cfg["sensors"])
    result = fit_model("quantile", train, seed=seed, epochs=epochs)
    selected = endpoints(cal, cfg["seed"] + 1)
    with torch.no_grad():
        x, mask = [torch.from_numpy(cal[k][selected]) for k in ("X", "mask")]
        pred = result.model(encode(x, mask), mask).numpy()
    margin = correction(pred, cal["capped"][selected])
    cfg.update(margin=margin, nominal=.9, calibration_engines=cal["engine"][selected].tolist(),
               calibration_cycles=cal["cycle"][selected].tolist())
    return result, cfg
