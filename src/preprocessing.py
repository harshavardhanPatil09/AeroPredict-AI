"""Column order is engine, cycle, three settings, then sensors S1 to S21."""
import numpy as np

from src.config import CFG, SPLITS, dataset


def validate(rows, engines=100):
    if rows.ndim != 2 or rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError("Expected 26 finite values per row")
    if not np.array_equal(np.unique(rows[:, 0]), np.arange(1, engines + 1)):
        raise ValueError("Unexpected engine IDs")
    for unit in range(1, engines + 1):
        cycles = rows[rows[:, 0] == unit, 1]
        if not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise ValueError(f"Duplicate, missing or unordered cycle on engine {unit}")


def engine_split(subset, seed=None, *, ordered=True):
    spec = dataset(subset)
    rng = np.random.default_rng(CFG["split_seed"] if seed is None else seed)
    ids = rng.permutation(np.arange(1, spec.engines + 1))
    groups = np.split(ids, [spec.train, spec.train + spec.validation])
    return {name: sorted(group.tolist()) if ordered else group.tolist()
            for name, group in zip(SPLITS, groups)}


def split_engines(seed):
    return engine_split("FD001", seed)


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
