"""Local, validated data access. Downloads and fitting belong to explicit preparation steps."""
import hashlib
import io
import json
from functools import lru_cache

import numpy as np

from src.config import BASE, CONFIGS, EXPERIMENTS, PROCESSED, PROJECT, RAW, SPLITS, dataset
from src.preprocessing import engine_split, validate


@lru_cache(maxsize=4)
def load_development(subset):
    """Training tables contain all development splits. Never read official test labels here."""
    spec = dataset(subset)
    path = RAW / f"train_{subset}.txt"
    expected = json.loads((CONFIGS / "development_checksums.json").read_text())[path.name]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    rows = np.loadtxt(io.BytesIO(content))
    validate(rows, spec.engines)
    rows.setflags(write=False)
    return rows


def load_processed(name):
    """Read prepared FD001 windows without sharing mutable tensors across callers."""
    if name not in SPLITS:
        raise ValueError(f"Unknown processed split: {name}")
    with np.load(PROCESSED / f"{name}.npz", allow_pickle=False) as archive:
        data = dict(archive)
    required = {"X", "mask", "cycle", "engine", "settings", "rul", "capped"}
    if not required.issubset(data):
        raise ValueError(f"Missing processed fields: {sorted(required - data.keys())}")
    with np.load(PROJECT / "artifacts/scaler.npz", allow_pickle=False) as scaler:
        if not np.array_equal(scaler["sensors"], BASE["sensors"]):
            raise ValueError("FD001 scaler sensor order differs from configuration")
    n = data["engine"].size
    shape = (n, BASE["window"])
    if (not n or data["X"].shape != (*shape, len(BASE["sensors"]))
            or data["mask"].shape != shape or data["settings"].shape != (n, 3)
            or any(data[k].shape != (n,) for k in ("cycle", "engine", "rul", "capped"))
            or data["mask"].dtype != np.bool_
            or any(not np.isfinite(data[k]).all() for k in required)):
        raise ValueError(f"Incompatible FD001 {name} arrays")
    if not np.array_equal(np.unique(data["engine"]), engine_split("FD001")[name]):
        raise ValueError(f"Unexpected engines in FD001 {name}")
    if not np.array_equal(data["capped"], np.minimum(data["rul"], BASE["cap"])):
        raise ValueError(f"Incompatible target cap in FD001 {name}")
    return data


def normalize(subset, rows):
    folder = EXPERIMENTS / subset
    multi = dataset(subset).multi_condition
    with np.load(folder / ("regime.npz" if multi else "global.npz")) as s:
        context = (rows[:, 2:5] - s["mu"]) / np.where(s["sd"] < 1e-8, 1, s["sd"])
        groups = ((context[:, None] - s["centers"])**2).sum(2).argmin(1)
        values = (rows[:, 5:] - s["means"][groups]) / s["scales"][groups]
    values = values[:, np.array(BASE["sensors"])-1].astype("float32")
    return values, context.astype('float32')


@lru_cache(maxsize=4)
def validation_rows(dataset):
    expected = engine_split(dataset)
    folder = EXPERIMENTS / dataset
    parts = json.loads((folder / "splits.json").read_text())
    if parts != expected:
        raise ValueError(f"Saved {dataset} split differs from configuration")
    units = parts["validation"]
    rows = load_development(dataset)
    return {u: rows[rows[:, 0] == u] for u in units}


@lru_cache(maxsize=4)
def recordings(dataset):
    units = validation_rows(dataset)
    rows = np.concatenate(list(units.values()))
    values, context = normalize(dataset, rows)
    return {u: (values[rows[:, 0] == u], context[rows[:, 0] == u]) for u in units}
