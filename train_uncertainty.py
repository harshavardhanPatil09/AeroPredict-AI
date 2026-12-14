"""Train on FD001 training engines only, then calibrate on separate engines."""
import json
from pathlib import Path

import numpy as np
import torch
from src.uncertainty import ROOT, QuantileGRU, correction, encode, endpoints, load_split, pinball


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


def main():
    torch.set_num_threads(2)
    cfg = json.loads(Path("configs/fd001.json").read_text())
    torch.manual_seed(cfg["seed"])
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
    x, mask, y = [torch.from_numpy(train[k]) for k in ("X", "mask", "capped")]
    model = QuantileGRU(x.size(-1), cfg["cap"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for epoch in range(16):
        total = 0.
        for idx in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            pred = model(augment(x[idx], mask[idx]), mask[idx])
            loss = pinball(pred, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"Epoch {epoch+1} | training pinball loss {total/len(x):.4f}", flush=True)
    model.eval()
    selected = endpoints(cal, cfg["seed"] + 1)
    with torch.no_grad():
        x, mask = [torch.from_numpy(cal[k][selected]) for k in ("X", "mask")]
        pred = model(encode(x, mask), mask).numpy()
    margin = correction(pred, cal["capped"][selected])
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), ROOT / "quantiles.pt")
    cfg.update(margin=margin, nominal=.9, calibration_engines=cal["engine"][selected].tolist(),
               calibration_cycles=cal["cycle"][selected].tolist())
    (ROOT / "calibration.json").write_text(json.dumps(cfg, indent=2))
    print("Calibration margin in cycles", margin)


if __name__ == "__main__":
    main()
