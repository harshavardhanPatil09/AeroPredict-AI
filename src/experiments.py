"""Fixed engine splits, training-only scalers and validation-only selection."""
import copy
import json
from time import perf_counter

import numpy as np
import psutil
import torch

from src.experiment_data import CFG, BASE, ROOT, windows
from src.hybrid import Hybrid
from src.uncertainty import pinball


@torch.no_grad()
def predict(model, batch):
    model.eval()
    return torch.cat([model(*(a[i:i+512] for a in batch[:3])) for i in range(0, len(batch[0]), 512)])


def train(subset, p, seed, name, search=False):
    torch.manual_seed(seed)
    x, mask, settings, y, _ = windows(subset, p, "train")
    val = windows(subset, p, "validation")
    cap = BASE["cap"]
    target = y.clamp(max=cap) if p["capped"] else y
    model = Hybrid(x.size(-1), p, subset in ("FD002", "FD004"))
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"])
    epochs = CFG["search_epochs" if search else "epochs"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=p["lr"]*.1)
    best, at = float("inf"), 0
    start = perf_counter()
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.randperm(len(x), generator=rng).split(p["batch"]):
            xb = x[idx]
            if p["sensor_dropout"]:
                xb = xb.masked_fill(torch.rand(len(idx), 1, x.size(2)) < .12, 0)
            opt.zero_grad()
            out = model(xb, mask[idx], settings[idx])
            loss = ((out[:, 0]-target[idx])/100).square().mean() + .25*pinball(out[:, 1:], target[idx])/100
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
        schedule.step()
        pred = predict(model, val)
        # Common objective for capped and full training labels.
        score = (pred[:, 0]-val[3]).square().mean().sqrt().item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite loss")
        if score < best:
            best, at, state = score, epoch, copy.deepcopy(model.state_dict())
        elif epoch-at >= CFG["patience"]:
            break
    duration = perf_counter()-start
    model.load_state_dict(state)
    pred = predict(model, val)
    actual = val[3]
    error = pred[:, 0]-actual
    clipped = pred[:, 0]-actual.clamp(max=cap)
    ref = actual.clamp(max=cap) if p["capped"] else actual
    low, high = pred[:, 1], pred[:, 3]
    damaged = val[0].clone()
    damaged[:, :, (3 if p["all_sensors"] else BASE["sensors"].index(4))] = 0
    outage = predict(model, (damaged, *val[1:]))[:, 0]-actual
    folder = ROOT / subset
    checkpoint = folder / f"{name}_{seed}.pt"
    if not search:
        torch.save(dict(parameters=p, state=state, seed=seed, subset=subset), checkpoint)
    times = []
    with torch.no_grad():
        for _ in range(35):
            tick = perf_counter()
            model(*(a[:1] for a in val[:3]))
            times.append((perf_counter()-tick)*1000)
    record = dict(subset=subset, run=name, seed=seed, epoch=at, epochs_run=epoch,
                  training_windows=len(y), validation_windows=len(actual),
                  rmse=best, mae=error.abs().mean().item(), bias=error.mean().item(),
                  capped_rmse=clipped.square().mean().sqrt().item(),
                  macro_mae=np.mean([error[val[4]==u].abs().mean().item() for u in val[4].unique()]),
                  offline_s4_rmse=outage.square().mean().sqrt().item(),
                  raw_coverage=((ref >= low) & (ref <= high)).float().mean().item(),
                  raw_width=(high-low).mean().item(), seconds=duration,
                  parameters=sum(a.numel() for a in model.parameters()),
                  weights_bytes=sum(a.numel()*a.element_size() for a in model.parameters()),
                  median_ms=np.median(times[5:]), rss_mb=psutil.Process().memory_info().rss/2**20,
                  **p)
    print(subset, name, seed, "RMSE", round(best, 2), "seconds", round(duration, 1), flush=True)
    return record
