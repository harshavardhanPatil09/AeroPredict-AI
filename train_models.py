"""Fit both baselines and retain the best validation checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch
import xgboost as xgb
from src.models import LifeEstimator, metrics

from src.datasets import OUT, load, matrix, tensors, predict


def fit_lstm(train, validation):
    x, mask, target = tensors(train)
    vx, vm, vy = tensors(validation)
    model = LifeEstimator(x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best, epoch_best = float("inf"), 0
    history = []
    for epoch in range(1, 101):
        model.train()
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x[batch], mask[batch]), target[batch].float())
            loss.backward()
            optimizer.step()
        score = metrics(vy.numpy(), predict(model, vx, vm))["RMSE"]
        history.append(score)
        print(f"Epoch {epoch} | validation RMSE {score:.3f}", flush=True)
        if score < best:
            best, epoch_best = score, epoch
            torch.save(model.state_dict(), OUT / "lstm.pt")
        elif epoch - epoch_best >= 7:
            break
    return history


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    config = json.loads(Path("configs/fd001.json").read_text())
    torch.manual_seed(config["seed"])
    train, val = load("train"), load("validation")
    if np.intersect1d(train["engine"], val["engine"]).size:
        raise ValueError("Training and validation engine IDs overlap")
    history = {}
    model = xgb.train({"objective": "reg:squarederror", "max_depth": 5, "eta": 0.05,
                       "tree_method": "hist", "nthread": 4, "seed": config["seed"]},
                      matrix(train), 500, evals=[(matrix(val), "validation")],
                      early_stopping_rounds=25, evals_result=history, verbose_eval=50)
    model[:model.best_iteration + 1].save_model(OUT / "xgboost.json")
    curves = {"XGBoost": history["validation"]["rmse"], "LSTM": fit_lstm(train, val)}
    (OUT / "history.json").write_text(json.dumps(curves, indent=2))
    from evaluate_models import evaluate
    evaluate()


if __name__ == "__main__":
    main()

