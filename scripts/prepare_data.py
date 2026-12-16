"""Run from the AeroPredict folder with python -m scripts.prepare_data."""
import json
from pathlib import Path
import numpy as np
from src.data_loading import load_development
from src.config import BASE
from src.files import prepare_files
from src.preprocessing import validate, split_engines, fit, windows
from src.report import report


def main():
    config = BASE
    raw = prepare_files()
    dev = load_development("FD001")
    validate(np.loadtxt(raw / "test_FD001.txt"))
    labels = np.loadtxt(raw / "RUL_FD001.txt")
    if labels.shape != (100,) or not np.isfinite(labels).all() or (labels < 0).any():
        raise ValueError("Invalid endpoint references")

    splits = split_engines(config["seed"])
    for folder in ("data/splits", "data/processed", "artifacts"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    Path("data/splits/fd001.json").write_text(json.dumps(splits, indent=2))
    train = dev[np.isin(dev[:, 0], splits["train"])]
    scaler = fit(train, config["sensors"])
    np.savez("artifacts/scaler.npz", mean=scaler[0], std=scaler[1], sensors=config["sensors"])
    counts = {}
    for name, ids in splits.items():
        groups = [windows(dev[dev[:, 0] == unit], config, scaler) for unit in ids]
        arrays = {key: np.concatenate([g[key] for g in groups]) for key in groups[0]}
        np.savez_compressed(f"data/processed/{name}.npz", **arrays)
        counts[name] = arrays["X"].shape
        print(name, counts[name])
    report(train, config, counts)
    print("Open artifacts/overview.png and artifacts/audit.md")


if __name__ == "__main__":
    main()
