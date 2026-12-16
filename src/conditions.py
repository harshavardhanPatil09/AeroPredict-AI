"""Operating-condition transforms shared by hybrid data loading and evaluation."""
from pathlib import Path

import numpy as np
import torch

from src.preprocessing import windows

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
