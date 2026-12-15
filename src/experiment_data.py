"""Development-only runs. No evaluation or calibration trajectories are fitted."""
import hashlib
import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from src.preprocessing import validate
from src.files import prepare_files
from study_conditions import cluster, nearest

ROOT = Path("artifacts/experiments")
CFG = json.loads(Path("configs/optimization.json").read_text())
BASE = json.loads(Path("configs/fd001.json").read_text())


def development_files():
    """Extract only the two additional training tables from NASA on fresh setups."""
    folder = Path("data/raw")
    folder.mkdir(parents=True, exist_ok=True)
    missing = [folder / f"train_{s}.txt" for s in ("FD003", "FD004")
               if not (folder / f"train_{s}.txt").exists()]
    if missing:
        with urlopen("https://data.nasa.gov/docs/legacy/CMAPSSData.zip", timeout=480) as response:
            content = response.read()
        expected = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("NASA archive changed. Verify the version before proceeding.")
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            for path in missing:
                path.write_bytes(archive.read(path.name))
    prepare_files("configs/development_checksums.json")


def partition(subset):
    n, v, c, _ = CFG["subsets"][subset]
    ids = np.random.default_rng(CFG["split_seed"]).permutation(np.arange(1, n+v+c+1))
    parts = {name: sorted(group.tolist()) for name, group in zip(
        ("train", "validation", "calibration"), np.split(ids, [n, n+v]))}
    original = {"FD001": "data/splits/fd001.json", "FD002": "artifacts/operating_conditions/splits.json"}
    if subset in original:
        saved = json.loads(Path(original[subset]).read_text())
        if parts != {name: sorted(values) for name, values in saved.items()}:
            raise ValueError("Original split mismatch")
    return parts


@lru_cache(maxsize=4)
def source(subset):
    rows = np.loadtxt(f"data/raw/train_{subset}.txt")
    validate(rows, sum(CFG["subsets"][subset][:3]))
    return rows


@lru_cache(maxsize=8)
def prepare(subset, regime=True):
    rows = source(subset)
    parts = partition(subset)
    folder = ROOT / subset
    folder.mkdir(parents=True, exist_ok=True)
    saved_split = folder / "splits.json"
    if saved_split.exists():
        if json.loads(saved_split.read_text()) != parts:
            raise ValueError("Use a separate experiment directory for new engine splits")
    else:
        saved_split.write_text(json.dumps(parts, indent=2))
    data = rows[~np.isin(rows[:, 0], parts["calibration"])]
    fit = np.isin(data[:, 0], parts["train"])
    mu = data[fit, 2:5].mean(0)
    sd = data[fit, 2:5].std(0)
    data[:, 2:5] = (data[:, 2:5] - mu) / np.where(sd < 1e-8, 1, sd)
    multi = subset in ("FD002", "FD004") and regime
    centers = cluster(data[fit, 2:5]) if multi else np.zeros((1, 3))
    labels = nearest(data[:, 2:5], centers)
    groups = [data[fit & (labels == i), 5:] for i in range(len(centers))]
    means = np.stack([g.mean(0) for g in groups])
    scales = np.stack([g.std(0) for g in groups])
    scales[scales < 1e-8] = 1
    data[:, 5:] = (data[:, 5:] - means[labels]) / scales[labels]
    path = folder / ("regime.npz" if multi else "global.npz")
    parameters = dict(centers=centers, means=means, scales=scales, mu=mu, sd=sd)
    if path.exists():
        with np.load(path) as saved:
            for key, value in parameters.items():
                np.testing.assert_allclose(saved[key], value, atol=1e-8)
    else:
        np.savez(path, **parameters)
    return data, parts


def windows(subset, params, group):
    if group not in ("train", "validation"):
        raise ValueError("Only training and validation engines are available in this study")
    data, parts = prepare(subset, params["regime"])
    stride = CFG["subsets"][subset][-1] if group == "train" else 1
    size = params["window"]
    channels = np.arange(21) if params["all_sensors"] else np.array(BASE["sensors"]) - 1
    chunks = []
    for unit in parts[group]:
        rows = data[data[:, 0] == unit]
        # Right padding after the last observation keeps GRU states causal.
        t = np.arange(0, len(rows), stride)
        length = np.minimum(t+1, size)
        idx = t[:, None] - length[:, None] + 1 + np.arange(size)
        mask = np.arange(size) < length[:, None]
        values = rows[:, 5:][:, channels][idx.clip(max=len(rows)-1)]
        values[~mask] = 0
        chunks.append((values.astype("f"), mask, rows[t, 2:5].astype("f"),
                       (len(rows)-1-t).astype("f"), np.full(len(t), unit)))
    return tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*chunks))
