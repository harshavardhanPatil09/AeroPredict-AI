"""Single-engine CSV input and repeatable sensor experiments."""
import io

import numpy as np
from fastapi import HTTPException

from backend import inference as ai
from src.data_loading import load_development
from src.sensor_csv import COLUMNS, parse_csv


def sample(model):
    rows = load_development(model.dataset)
    unit = next(iter(model.data))
    stream = io.StringIO()
    stream.write(",".join(COLUMNS) + "\n")
    np.savetxt(stream, rows[rows[:, 0] == unit][:240], delimiter=",", fmt="%.12g")
    return stream.getvalue()


def upload(model, body):
    try:
        rows = parse_csv(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return model.from_rows(rows, explain=True)


def experiment(model, unit, cycle, noise, loss, offline, duration):
    if not set(offline).issubset(ai.sensors):
        raise HTTPException(422, "Choose model sensors only.")
    values, context = model.data[unit]
    x = values[:cycle].copy()
    tail = x[-duration:]
    rng = np.random.default_rng(1000 + unit)
    tail += rng.normal(0, noise, tail.shape)
    tail[rng.random(tail.shape) < loss / 100] = np.nan
    for sensor in offline:
        tail[:, ai.sensors.index(sensor)] = np.nan
    return dict(original=[p[1] for p in model.trajectory(unit)[:cycle]],
                history=model.predict(*model.windows(x, context[:cycle])),
                missing=int(np.isnan(tail).sum()), total=tail.size)
