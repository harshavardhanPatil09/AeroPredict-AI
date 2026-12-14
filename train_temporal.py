"""Train GRU variants independently of the saved baseline models."""
import json
from pathlib import Path
import numpy as np
import torch
from src.datasets import load, OUT, tensors
from src.models import metrics
from src.temporal import TemporalRegressor, VARIANTS


@torch.no_grad()
def infer(model, inputs):
    model.eval()
    return torch.cat([model(*(v[i:i+256] for v in inputs))
                      for i in range(0, len(inputs[0]), 256)]).numpy()


def fit(variant, train, val, path, seed, epochs=100):
    torch.manual_seed(seed)
    *inputs, target = train
    model = TemporalRegressor(inputs[0].size(-1), variant, 3 if len(inputs) == 3 else 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    curve = []
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(target)).split(64):
            optimizer.zero_grad()
            pred = model(*(v[idx] for v in inputs))
            loss = torch.nn.functional.mse_loss(pred, target[idx].float())
            loss.backward()
            optimizer.step()
        score = metrics(val[-1].numpy(), infer(model, val[:-1]))["RMSE"]
        if not np.isfinite(score):
            raise ValueError("Non-finite validation score")
        print(path.stem, epoch+1, round(score, 3), flush=True)
        if not curve or score < min(curve):
            torch.save(model.state_dict(), path)
        curve.append(score)
        if epoch - np.argmin(curve) >= 7:
            break
    return curve


def main():
    torch.set_num_threads(4)
    config = json.loads(Path("configs/fd001.json").read_text())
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
