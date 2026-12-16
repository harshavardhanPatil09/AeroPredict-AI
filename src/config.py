"""Shared C-MAPSS configuration. Keep the original JSON files compatible with saved runs."""
import json
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT / "configs"
RAW = PROJECT / "data/raw"
PROCESSED = PROJECT / "data/processed"
EXPERIMENTS = PROJECT / "artifacts/experiments"
SPLITS = ("train", "validation", "calibration")


@dataclass(frozen=True)
class Dataset:
    train: int
    validation: int
    calibration: int
    stride: int
    multi_condition: bool

    @property
    def engines(self):
        return self.train + self.validation + self.calibration


def load_config(folder=CONFIGS):
    base = json.loads((folder / "fd001.json").read_text())
    experiments = json.loads((folder / "optimization.json").read_text())
    sensors = base.get("sensors")
    if (not isinstance(sensors, list) or not sensors
            or any(type(s) is not int or not 1 <= s <= 21 for s in sensors)
            or len(set(sensors)) != len(sensors)):
        raise ValueError("Choose distinct sensor IDs from 1 to 21")
    if type(base.get("seed")) is not int or base["seed"] < 0 or base["seed"] != experiments.get("split_seed"):
        raise ValueError("Base and experiment split seeds must agree")
    for key in ("cap", "window"):
        if type(base.get(key)) is not int or base[key] < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    subsets = experiments.get("subsets", {})
    if set(subsets) != {"FD001", "FD002", "FD003", "FD004"}:
        raise ValueError("Expected FD001 through FD004 in optimization.json")
    datasets = {}
    for name, counts in subsets.items():
        if (not isinstance(counts, list) or len(counts) != 4
                or any(type(n) is not int or n < 1 for n in counts)):
            raise ValueError(f"{name} needs positive train, validation, calibration counts and stride")
        datasets[name] = Dataset(*counts, multi_condition=name in ("FD002", "FD004"))
    return base, experiments, datasets


BASE, CFG, DATASETS = load_config()


def dataset(name):
    if name not in DATASETS:
        raise ValueError(f"Unknown C-MAPSS dataset: {name}")
    return DATASETS[name]
