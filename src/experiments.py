"""Fixed engine splits, training-only scalers and validation-only selection."""
from time import perf_counter

import numpy as np
import psutil
import torch

from src.checkpoints import save_checkpoint
from src.config import BASE, CFG, EXPERIMENTS as ROOT
from src.evaluation import hybrid_metrics, metrics
from src.experiment_data import windows
from src.training import fit_model, predict_hybrid as predict


def train(subset, p, seed, name, search=False):
    training = windows(subset, p, "train")
    val = windows(subset, p, "validation")
    cap = BASE["cap"]
    start = perf_counter()
    result = fit_model("hybrid", training, val, subset=subset, params=p, seed=seed,
                       epochs=CFG["search_epochs" if search else "epochs"])
    duration = perf_counter()-start
    model = result.model
    at, epoch = result.selected_epoch, len(result.history)
    best = result.history[at-1]
    pred = predict(model, val)
    actual = val[3]
    error = pred[:, 0]-actual
    scores = hybrid_metrics(actual, pred, cap, capped=p["capped"])
    np.testing.assert_allclose(scores["rmse"], best, atol=1e-4, rtol=0)
    damaged = val[0].clone()
    damaged[:, :, (3 if p["all_sensors"] else BASE["sensors"].index(4))] = 0
    outage = metrics(actual, predict(model, (damaged, *val[1:]))[:, 0])
    folder = ROOT / subset
    checkpoint = folder / f"{name}_{seed}.pt"
    if not search:
        save_checkpoint(checkpoint, model, params=p, seed=seed, subset=subset)
    times = []
    with torch.no_grad():
        for _ in range(35):
            tick = perf_counter()
            model(*(a[:1] for a in val[:3]))
            times.append((perf_counter()-tick)*1000)
    record = dict(subset=subset, run=name, seed=seed, epoch=at, epochs_run=epoch,
                  training_windows=len(training[0]), validation_windows=len(actual),
                  rmse=scores["rmse"], mae=scores["mae"], bias=scores["bias"],
                  capped_rmse=scores["capped_rmse"],
                  macro_mae=np.mean([error[val[4]==u].abs().mean().item() for u in val[4].unique()]),
                  offline_s4_rmse=outage["RMSE"], raw_coverage=scores["raw_coverage"],
                  raw_width=scores["raw_width"], seconds=duration,
                  parameters=sum(a.numel() for a in model.parameters()),
                  weights_bytes=sum(a.numel()*a.element_size() for a in model.parameters()),
                  median_ms=np.median(times[5:]), rss_mb=psutil.Process().memory_info().rss/2**20,
                  **p)
    print(subset, name, seed, "RMSE", round(best, 2), "seconds", round(duration, 1), flush=True)
    return record
