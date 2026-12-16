"""Compare global and regime scaling with identical context-aware CNN-GRUs."""
import json
from src.conditions import ROOT, cluster, examples, nearest, whitening_matrix
import numpy as np
import torch
from src.checkpoints import load_checkpoint
from src.data_loading import load_development
from src.config import BASE
from src.files import prepare_files
from src.preprocessing import engine_split
from src.evaluation import metrics
from src.training import fit_model, infer


def main(reuse=False):
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = BASE
    prepare_files("configs/fd002_checksums.json")
    data = load_development("FD002")
    splits = engine_split("FD002", ordered=False)
    train, calibration = splits["train"], splits["calibration"]
    (ROOT / "splits.json").write_text(json.dumps(splits))
    data = data[~np.isin(data[:, 0], calibration)]
    training = np.isin(data[:, 0], train)
    settings = data[training, 2:5]
    mu, sd = settings.mean(0), settings.std(0)
    data[:, 2:5] = (data[:, 2:5] - mu) / sd
    centers = cluster(data[training, 2:5])
    labels = nearest(data[:, 2:5], centers)
    channels = np.array(cfg["sensors"]) + 4
    report = ["# FD002 operating conditions", "",
              "182 training engines, 39 validation engines and 39 reserved for calibration.",
              "Training uses every fifth window per engine. Validation uses every cycle.",
              "All models receive standardized current settings. Targets are capped at 125 cycles.",
              "Global uses training z-scores. Whitened adds global ZCA decorrelation. Regime uses six separate scalers.", "",
              "| Group | Training rows | Validation rows | Mean settings |",
              "|---|---:|---:|---|"]
    for i, center in enumerate(centers):
        count = np.sum(training & (labels == i))
        held = np.sum(~training & (labels == i))
        report.append(f"| {i+1} | {count} | {held} | {np.round(center*sd+mu, 4).tolist()} |")
    report += ["", "| Scaling | Best epoch | RMSE | MAE | Bias | PHM |", "|---|---:|---:|---:|---:|---:|"]
    outputs = data[~training, :2].tolist()
    for name, groups in [("global", np.zeros_like(labels)), ("regime", labels),
                         ("whitened", np.zeros_like(labels))]:
        groups_train = [data[training & (groups == i)][:, channels] for i in np.unique(groups)]
        means = np.stack([g.mean(0) for g in groups_train])
        scales = np.stack([g.std(0) for g in groups_train])
        scales[scales < 1e-8] = 1
        scaled = data.copy()
        scaled[:, channels] = (data[:, channels] - means[groups]) / scales[groups]
        params = dict(centers=centers, mu=mu, sd=sd, means=means, scales=scales, sensors=cfg["sensors"])
        if name == "whitened":
            params["zca"] = whitening_matrix(scaled[training][:, channels])
            scaled[:, channels] = scaled[:, channels] @ params["zca"]
        valid = examples(scaled[~training], cfg, 1)
        path = ROOT / f"{name}.pt"
        if reuse and name != "whitened":
            with np.load(ROOT / f"{name}.npz") as saved:
                for key, value in params.items():
                    np.testing.assert_allclose(saved[key], value)
            curve = json.loads((ROOT / f"{name}.json").read_text())
        else:
            np.savez(ROOT / f"{name}.npz", **params)
            dev = examples(scaled[training], cfg, 5)
            curve = fit_model("attention", dev, valid, checkpoint=path, seed=cfg["seed"], epochs=20).history
            (ROOT / f"{name}.json").write_text(json.dumps(curve))
        model, _ = load_checkpoint("attention", path, len(channels), context_size=3)
        pred = infer(model, valid[:-1])
        actual = valid[-1].numpy()
        scores = metrics(actual, pred)
        if not np.isclose(scores["RMSE"], min(curve)):
            raise ValueError("Checkpoint mismatch")
        report.append(f"| {name} | {np.argmin(curve)+1} | " +
                      " | ".join(f"{s:.3f}" for s in scores.values()) + " |")
        for row, truth, value in zip(outputs, actual, pred):
            if name == "global":
                row.append(truth)
            row.append(value)
    np.savetxt(ROOT / "predictions.csv", outputs, delimiter=",", fmt="%.8g",
               header="engine,cycle,capped,global,regime,whitened", comments="")
    (ROOT / "comparison.md").write_text(chr(10).join(report))


if __name__ == "__main__":
    main()
