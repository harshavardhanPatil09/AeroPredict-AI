from pathlib import Path
import numpy as np
import torch
import xgboost as xgb
from src.models import features

OUT = Path("artifacts/models")


def load(name):
    with np.load(f"data/processed/{name}.npz") as data:
        return dict(data)


def matrix(data):
    return xgb.DMatrix(features(data["X"], data["mask"]), label=data["capped"], nthread=4)


def tensors(data):
    return [torch.from_numpy(data[k]) for k in ("X", "mask", "capped")]


@torch.no_grad()
def predict(model, x, mask):
    model.eval()
    return torch.cat([model(a, b) for a, b in zip(x.split(256), mask.split(256))]).numpy()



