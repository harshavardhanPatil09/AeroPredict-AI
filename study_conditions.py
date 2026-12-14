"""Compare global and regime scaling with identical context-aware CNN-GRUs."""
import json
from pathlib import Path
import numpy as np
import torch
from src.files import prepare_files
from src.preprocessing import validate, windows
from src.temporal import TemporalRegressor
from src.models import metrics
from train_temporal import fit, infer

ROOT = Path("artifacts/operating_conditions")


def nearest(settings, centers):
    return ((settings[:, None] - centers) ** 2).sum(2).argmin(1)


def cluster(settings):
    # Deterministic farthest-first initialization followed by Lloyd updates.
    centers = settings[:1]
    for _ in range(5):
        distance = ((settings - centers[nearest(settings, centers)]) ** 2).sum(1)
        centers = np.vstack((centers, settings[distance.argmax()]))
    for _ in range(50):
        labels = nearest(settings, centers)
        updated = np.stack([settings[labels == i].mean(0) for i in range(6)])
        if not np.isfinite(updated).all():
            raise ValueError("Empty operating condition")
        if np.allclose(centers, updated):
            return updated
        centers = updated
    raise ValueError("Clustering did not converge")


def examples(rows, config, stride):
    groups = [windows(rows[rows[:, 0] == unit], config, (0., 1.)) for unit in np.unique(rows[:, 0])]
    return [torch.from_numpy(np.concatenate([g[k][::stride] for g in groups])).float()
            if k != "mask" else torch.from_numpy(np.concatenate([g[k][::stride] for g in groups]))
            for k in ("X", "mask", "settings", "capped")]


def whitening_matrix(training_values):
    """Balance correlated sensor directions with one global ZCA transform."""
    covariance = np.cov(training_values, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    return (vectors / np.sqrt(np.maximum(values, 0) + 1e-8)) @ vectors.T


def main(reuse=False):
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(Path("configs/fd001.json").read_text())
    raw = prepare_files("configs/fd002_checksums.json")
    data = np.loadtxt(raw / "train_FD002.txt")
    validate(data, 260)
    ids = np.random.default_rng(cfg["seed"]).permutation(np.arange(1, 261))
    train, val, calibration = np.split(ids, [182, 221])
    splits = dict(train=train.tolist(), validation=val.tolist(), calibration=calibration.tolist())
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
            curve = fit("attention", dev, valid, path, cfg["seed"], epochs=20)
            (ROOT / f"{name}.json").write_text(json.dumps(curve))
        model = TemporalRegressor(len(channels), "attention", 3)
        model.load_state_dict(torch.load(path, weights_only=True))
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
