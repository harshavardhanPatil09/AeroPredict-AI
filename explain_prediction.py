"""Explain the median estimate using a training-mean sensor reference."""
import argparse
import json
import numpy as np
import torch
from src.uncertainty import ROOT, bounds, encode, load_split, restore


def integrated_gradients(model, x, mask, steps=256):
    alpha = (torch.arange(steps, dtype=x.dtype) + .5) / steps
    path = (x * alpha[:, None, None]).requires_grad_()
    masks = mask.expand(steps, -1)
    output = model(encode(path, masks), masks)[:, 1]
    gradient, = torch.autograd.grad(output.sum(), path)
    return x[0] * gradient.mean(0)


def explain(unit, cycle):
    model, meta = restore()
    data = load_split("validation")
    match = np.flatnonzero((data["engine"] == unit) & (data["cycle"] == cycle))
    if not len(match):
        raise ValueError("Choose an available validation engine and cycle from artifacts/predictions.csv")
    x, mask = [torch.from_numpy(data[k][match]) for k in ("X", "mask")]
    contributions = integrated_gradients(model, x, mask)
    with torch.no_grad():
        pred = model(encode(x, mask), mask).numpy()
        low, median, high = bounds(pred, meta["margin"], meta["cap"])[0].tolist()
        baseline = model(encode(torch.zeros_like(x), mask), mask)[0, 1].item()
        residual = median - baseline - contributions.sum().item()
        blocks = {}
        first = x.size(1) - int(mask.sum())
        for start in range(first, x.size(1), 5):
            end = min(start + 5, x.size(1))
            changed = x.clone()
            changed[:, start:end] = 0
            value = model(encode(changed, mask), mask)[0, 1].item()
            blocks[f"{cycle-x.size(1)+start+1}-{cycle-x.size(1)+end}"] = median - value
    scores = dict(zip([f"S{i}" for i in meta["sensors"]], contributions.sum(0).tolist()))
    scores = dict(sorted(scores.items(), key=lambda item: -abs(item[1])))
    result = dict(engine=unit, cycle=cycle, capped_target=int(data["capped"][match[0]]),
                  median=median, lower=low, upper=high, mean_sensor_reference=baseline,
                  integrated_gradients_cycles=scores, completeness_error_cycles=residual,
                  temporal_occlusion_cycles=blocks)
    path = ROOT / f"engine_{unit:03d}_cycle_{cycle}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"Engine {unit:03d} at {cycle} | median {median:.2f}, interval [{low:.2f}, {high:.2f}] cycles")
    print(f"Mean-sensor reference {baseline:.2f} | attribution residual {residual:.5f} cycles")
    for key, value in list(scores.items())[:5]:
        print(f"{key}: {value:+.2f} cycles")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=int, default=7)
    parser.add_argument("--cycle", type=int, default=240)
    args = parser.parse_args()
    torch.set_num_threads(2)
    explain(args.engine, args.cycle)
