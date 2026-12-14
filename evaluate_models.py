"""Recreate the validation report from saved models without retraining."""
import csv
import json
import numpy as np
import torch
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.datasets import OUT, load, matrix, tensors, predict
from src.models import LifeEstimator, metrics
from src.temporal import TemporalRegressor, VARIANTS


def evaluate():
    torch.set_num_threads(4)
    val = load("validation")
    x, mask, _ = tensors(val)
    model = LifeEstimator(x.shape[-1])
    model.load_state_dict(torch.load(OUT / "lstm.pt", weights_only=True, map_location="cpu"))
    tree = xgb.Booster({"nthread": 4})
    tree.load_model(OUT / "xgboost.json")
    predictions = {"XGBoost": tree.predict(matrix(val)).clip(0), "LSTM": predict(model, x, mask)}
    history = json.loads((OUT / "history.json").read_text())
    temporal = OUT / "temporal_history.json"
    if temporal.exists():
        history.update(json.loads(temporal.read_text()))
        for name, variant in VARIANTS.items():
            network = TemporalRegressor(x.shape[-1], variant)
            network.load_state_dict(torch.load(OUT / f"{variant}.pt", weights_only=True))
            predictions[name] = predict(network, x, mask)
            score = metrics(val["capped"], predictions[name])["RMSE"]
            if not np.isclose(score, min(history[name]), atol=1e-4):
                raise ValueError(f"Validation data or checkpoint mismatch for {name}")
    results = ["# AeroPredict | FD001 validation", "",
               "All models learned capped targets. All validation cycles are included.",
               "Errors are measured in cycles. Bias is predicted minus actual. PHM is a sum across windows.",
               "This is a model selection comparison on complete trajectories, separate from official endpoint testing.", "",
               "| Reference | Model | RMSE | MAE | Bias | PHM |",
               "|---|---|---:|---:|---:|---:|"]
    for key in ("capped", "rul"):
        for name, pred in predictions.items():
            scores = metrics(val[key], pred)
            print(key, name, scores)
            label = "Uncapped" if key == "rul" else "Capped"
            results.append(f"| {label} | {name} | " + " | ".join(f"{v:,.2f}" for v in scores.values()) + " |")
    results.extend(["", "## Best validation checkpoints"])
    for name, curve in history.items():
        results.append(f"- {name} | {np.argmin(curve)+1} of {len(curve)} rounds or epochs")
    (OUT.parent / "validation.md").write_text(chr(10).join(results))
    with (OUT.parent / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["engine", "cycle", "rul", "capped", *predictions])
        writer.writerows(zip(val["engine"], val["cycle"], val["rul"], val["capped"], *predictions.values()))

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=[1.65, 1])
    ids = np.unique(val["engine"])
    chosen = ids[0]
    selected = val["engine"] == chosen
    colors = ["#007c83", "#ab4a17", "#7454ad", "#4278c2", "#bf3974"]
    cycles = val["cycle"][selected]
    left.plot(cycles, val["capped"][selected], color="#172d47", ls="--", lw=2.5, label="Capped target")
    for (name, pred), color in zip(predictions.items(), colors):
        left.plot(cycles, pred[selected], color=color, label=name, alpha=.85)
    left.set(xlabel="Observed cycle", ylabel="Remaining cycles", title=f"Validation engine {chosen:03d}")
    left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3)
    for i, ((name, pred), color) in enumerate(zip(predictions.items(), colors)):
        errors = [metrics(val["capped"][val["engine"] == u], pred[val["engine"] == u])["RMSE"] for u in ids]
        offset = (i - (len(predictions)-1)/2) * .15
        right.scatter(errors, np.arange(len(ids)) + offset, color=color, label=name, s=15)
    right.set_yticks(np.arange(len(ids)), ids)
    right.set(title="Error by validation engine", xlabel="Capped RMSE in cycles", ylabel="Engine ID")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.14)
    fig.suptitle("AeroPredict   /   FD001 validation", fontsize=16, weight="bold", color="#172d47")
    fig.tight_layout()
    fig.savefig(OUT.parent / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
