"""Regenerate published FD001 checkpoints. Use pipeline.py train for isolated runs."""
import argparse
import json

import numpy as np
import torch

from src.checkpoints import save_checkpoint
from src.config import BASE
from src.datasets import OUT, load, tensors
from src.temporal import VARIANTS
from src.training import fit_model, train_calibrated
from src.uncertainty import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("baseline", "temporal", "quantile"))
    group = parser.parse_args().group
    seed = BASE["seed"]
    if group == "quantile":
        result, cfg = train_calibrated(seed)
        save_checkpoint(ROOT / "quantiles.pt", result.model, calibration=cfg)
        print("Calibration margin in cycles", cfg["margin"])
        return

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    train, val = load("train"), load("validation")
    if np.intersect1d(train["engine"], val["engine"]).size:
        raise ValueError("Training and validation engine IDs overlap")
    OUT.mkdir(parents=True, exist_ok=True)
    curves = {}
    variants = VARIANTS
    history = "temporal_history.json"
    if group == "baseline":
        tree = fit_model("xgboost", train, val, seed=seed)
        save_checkpoint(OUT / "xgboost.json", tree.model)
        curves["XGBoost"] = tree.history
        variants = {"LSTM": "lstm"}
        history = "history.json"

    for name, variant in variants.items():
        curves[name] = fit_model(variant, tensors(train), tensors(val), seed=seed,
                                 checkpoint=OUT / f"{variant}.pt").history
    (OUT / history).write_text(json.dumps(curves, indent=2))
    if group == "baseline":
        from scripts.evaluate_models import evaluate
        evaluate()


if __name__ == "__main__":
    main()
