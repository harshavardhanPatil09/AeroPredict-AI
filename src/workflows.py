"""CLI workflows built on the same checkpoints and validation splits as the dashboard."""
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from src.checkpoints import save_checkpoint
from src.config import BASE, CFG, EXPERIMENTS, PROJECT
from src.data_loading import load_processed
from src.datasets import tensors
from src.evaluation import validation_scores
from src.experiment_data import windows
from src.inference import HYBRIDS, Predictor, default_path, supported
from src.sensor_csv import MAX_BYTES, parse_csv
from src.training import fit_model, train_calibrated


def train(name, subset, seed, epochs, output):
    if output is not None and output.exists():
        raise ValueError(f"Choose a new output directory. Already exists: {output}")
    options = {}
    if name in HYBRIDS:
        p = (json.loads((EXPERIMENTS / "best_parameters.json").read_text())
             if name == "hybrid" else dict(CFG["base"], capped=False))
        result = fit_model("hybrid", windows(subset, p, "train"), windows(subset, p, "validation"),
                           subset=subset, seed=seed, params=p, epochs=epochs)
        options = dict(subset=subset, seed=seed, params=p)
    elif name == "quantile":
        result, options["calibration"] = train_calibrated(seed, epochs)
    else:
        train_data, val = load_processed("train"), load_processed("validation")
        if name != "xgboost":
            train_data, val = tensors(train_data), tensors(val)
        result = fit_model(name, train_data, val, seed=seed, epochs=epochs)

    if output is None:
        root = PROJECT / "artifacts/runs"
        root.mkdir(exist_ok=True, parents=True)
        output = Path(mkdtemp(dir=root, prefix=f"{subset}-{name}-"))
    else:
        output.mkdir(parents=True, exist_ok=False)
    path = output / default_path(name, subset, seed).name
    save_checkpoint(path, result.model, **options)
    summary = dict(model=name, dataset=subset, seed=seed, checkpoint=str(path.resolve()),
                   metric=result.metric, selected_epoch=result.selected_epoch,
                   epochs_run=len(result.history), score=result.history[result.selected_epoch-1])
    write_json(output / "training.json", dict(summary, history=result.history))
    return summary


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def evaluate(name, subset, seed, path=None, target=None):
    model = Predictor(name, subset, path=path, seed=seed)
    target = target or ("full" if model.cap is None else "capped")
    return validation_scores(model, target, detailed=True)


def predict_csv(name, subset, seed, path, source):
    with source.open("rb") as stream:
        rows = parse_csv(stream.read(MAX_BYTES + 1))
    model = Predictor(name, subset, path=path, seed=seed)
    prediction = model.from_rows(rows)
    low, estimate, high = prediction["history"][-1]
    result = dict(model=name, dataset=subset, engine=prediction["unit"], cycle=len(rows),
                  remaining_cycles=estimate)
    if low is not None:
        result["interval_90"] = [low, high]
    return result


def prepare_data():
    """Populate missing local windows without replacing checkpoints or reports."""
    from src.config import PROCESSED
    from src.data_loading import load_development
    from src.experiment_data import development_files, partition
    from src.preprocessing import windows as sensor_windows

    development_files()
    rows = load_development("FD001")
    with np.load(PROJECT / "artifacts/scaler.npz") as scale:
        np.testing.assert_array_equal(scale["sensors"], BASE["sensors"])
        scaler = scale["mean"], scale["std"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, units in partition("FD001").items():
        path = PROCESSED / f"{name}.npz"
        if not path.exists():
            groups = [sensor_windows(rows[rows[:, 0] == unit], BASE, scaler) for unit in units]
            arrays = {key: np.concatenate([g[key] for g in groups]) for key in groups[0]}
            with path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
        counts[name] = len(load_processed(name)["engine"])
    return dict(development_files=4, FD001_windows=counts)
