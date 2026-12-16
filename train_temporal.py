"""Train GRU variants independently of the saved baseline models."""
import json
import numpy as np
import torch
from src.config import BASE
from src.datasets import load, OUT, tensors
from src.temporal import VARIANTS
from src.training import fit_model, infer


def fit(variant, train, val, path, seed, epochs=100):
    return fit_model(variant, train, val, checkpoint=path, seed=seed, epochs=epochs).history


def main():
    torch.set_num_threads(4)
    config = BASE
    train, val = load("train"), load("validation")
    if np.intersect1d(train["engine"], val["engine"]).size:
        raise ValueError("Overlapping engines")
    OUT.mkdir(parents=True, exist_ok=True)
    curves = {}
    for name, variant in VARIANTS.items():
        curves[name] = fit(variant, tensors(train), tensors(val), OUT / f"{variant}.pt", config["seed"])
    (OUT / "temporal_history.json").write_text(json.dumps(curves, indent=2))


if __name__ == "__main__":
    main()
