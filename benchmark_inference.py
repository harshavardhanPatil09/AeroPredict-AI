"""Reload the selected runs, verify validation errors and measure single-window CPU cost."""
import csv
from time import perf_counter

import numpy as np
import psutil
import torch

from optimize_models import write_csv
from src.experiment_data import CFG, ROOT, development_files, windows
from src.experiments import predict
from src.hybrid import Hybrid


def records(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    development_files()
    results, engines = [], []
    for row in records("seeds"):
        subset, seed = row["subset"], int(row["seed"])
        path = ROOT / subset / f"selected_{seed}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        params = saved["parameters"]
        if saved["seed"] != seed or saved["subset"] != subset:
            raise ValueError("Wrong model metadata")
        batch = windows(subset, params, "validation")
        model = Hybrid(batch[0].size(-1), params, subset in ("FD002", "FD004"))
        model.load_state_dict(saved["state"])
        pred = predict(model, batch)
        error = (pred[:, 0] - batch[3]).double().numpy()
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), float(row["rmse"]), rtol=1e-5)
        if not torch.isfinite(pred).all() or (pred[:, 1:].diff(dim=1) < 0).any():
            raise ValueError("Invalid quantiles")
        for unit in np.unique(batch[4]):
            e = error[batch[4].numpy() == unit]
            engines.append(dict(subset=subset, seed=seed, engine=unit, windows=len(e),
                                mae=np.mean(abs(e)), rmse=np.sqrt(np.mean(e**2)), bias=e.mean()))
        times = []
        for i in np.linspace(0, len(error)-1, 110, dtype=int):
            args = tuple(x[i:i+1] for x in batch[:3])
            start = perf_counter()
            model(*args)
            times.append((perf_counter()-start)*1000)
        results.append(dict(subset=subset, seed=seed, parameters=row["parameters"],
                            file_bytes=path.stat().st_size, training_seconds=row["seconds"],
                            median_ms=np.median(times[10:]), p95_ms=np.percentile(times[10:],95),
                            process_rss_mib=psutil.Process().memory_info().rss/2**20))
        print(subset, seed, "validated", flush=True)
    if len(results) != len(CFG["seeds"]) * len(CFG["subsets"]):
        raise ValueError("Incomplete seed study")
    write_csv(ROOT / "inference.csv", results)
    write_csv(ROOT / "engine_metrics.csv", engines)


if __name__ == "__main__":
    main()
