"""Column order is engine, cycle, three settings, then sensors S1 to S21."""
import numpy as np


def validate(rows, engines=100):
    if rows.ndim != 2 or rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError("Expected 26 finite values per row")
    if not np.array_equal(np.unique(rows[:, 0]), np.arange(1, engines + 1)):
        raise ValueError("Unexpected engine IDs")
    for unit in range(1, engines + 1):
        cycles = rows[rows[:, 0] == unit, 1]
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise ValueError(f"Duplicate, missing or unordered cycle on engine {unit}")


def split_engines(seed):
    ids = np.random.default_rng(seed).permutation(np.arange(1, 101))
    return {"train": sorted(ids[:70].tolist()), "validation": sorted(ids[70:85].tolist()),
            "calibration": sorted(ids[85:].tolist())}


def fit(train, sensors):
    selected = train[:, np.array(sensors) + 4]
    std = selected.std(axis=0)
    if np.any(std < 1e-10):
        raise ValueError("Remove constant channels before scaling")
    return selected.mean(axis=0), std


def windows(engine, config, scaler):
    """One example per cycle. Zero padding represents the training mean."""
    size = config["window"]
    mean, std = scaler
    values = (engine[:, np.array(config["sensors"]) + 4] - mean) / std
    padded = np.pad(values, ((size - 1, 0), (0, 0)))
    x = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0).swapaxes(1, 2)
    cycles = engine[:, 1].astype(int)
    rul = cycles[-1] - cycles
    return dict(X=x.astype("float32"), mask=cycles[:, None] > np.arange(size)[::-1],
                engine=engine[:, 0].astype(int), cycle=cycles, settings=engine[:, 2:5],
                rul=rul, capped=np.minimum(rul, config["cap"]))
