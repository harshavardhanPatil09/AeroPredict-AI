"""Train on FD001 training engines only, then calibrate on separate engines."""
import json
from pathlib import Path

import numpy as np
import torch
from src.checkpoints import save_checkpoint
from src.config import BASE
from src.training import fit_model
from src.uncertainty import ROOT, correction, encode, endpoints, load_split


def main():
    torch.set_num_threads(2)
    cfg = dict(BASE)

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
    model = fit_model("quantile", train, seed=cfg["seed"]).model
    selected = endpoints(cal, cfg["seed"] + 1)
    with torch.no_grad():
        x, mask = [torch.from_numpy(cal[k][selected]) for k in ("X", "mask")]
        pred = model(encode(x, mask), mask).numpy()
    margin = correction(pred, cal["capped"][selected])
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg.update(margin=margin, nominal=.9, calibration_engines=cal["engine"][selected].tolist(),
               calibration_cycles=cal["cycle"][selected].tolist())
    save_checkpoint(ROOT / "quantiles.pt", model, calibration=cfg)
    print("Calibration margin in cycles", margin)


if __name__ == "__main__":
    main()
