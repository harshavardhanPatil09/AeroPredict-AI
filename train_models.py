"""Fit both baselines and retain the best validation checkpoints."""
import json
import numpy as np
import torch

from src.checkpoints import save_checkpoint
from src.config import BASE
from src.datasets import OUT, load, tensors
from src.training import fit_model


def fit_lstm(train, validation):
    return fit_model("lstm", tensors(train), tensors(validation), seed=BASE["seed"],
                         checkpoint=OUT / "lstm.pt").history


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    config = BASE
    torch.manual_seed(config["seed"])
    train, val = load("train"), load("validation")
    if np.intersect1d(train["engine"], val["engine"]).size:
        raise ValueError("Training and validation engine IDs overlap")
    tree = fit_model("xgboost", train, val, seed=config["seed"])
    save_checkpoint(OUT / "xgboost.json", tree.model)
    curves = {"XGBoost": tree.history, "LSTM": fit_lstm(train, val)}
    (OUT / "history.json").write_text(json.dumps(curves, indent=2))
    from evaluate_models import evaluate
    evaluate()


if __name__ == "__main__":
    main()
