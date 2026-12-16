"""Single-engine CSV input and repeatable sensor experiments."""
import csv
import io

import numpy as np
from fastapi import HTTPException

from backend import inference as ai
from src.data_loading import load_development

COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3",
           *(f"s{i}" for i in range(1, 22))]


def sample(model):
    rows = load_development(model.dataset)
    unit = next(iter(model.data))
    stream = io.StringIO()
    stream.write(",".join(COLUMNS) + "\n")
    np.savetxt(stream, rows[rows[:, 0] == unit][:240], delimiter=",", fmt="%.12g")
    return stream.getvalue()


def upload(model, body):
    try:
        reader = csv.reader(io.StringIO(body.decode("utf-8-sig")), strict=True)
        if [v.strip().lower() for v in next(reader, [])] != COLUMNS:
            raise ValueError("Use the sample headers in order, from unit to s21.")
        rows = []
        for i, row in enumerate(reader, 2):
            if not row:
                continue
            if len(rows) == 500:
                raise ValueError("Use at most 500 cycles.")
            if len(row) != len(COLUMNS):
                raise ValueError(f"Row {i} requires 26 columns.")
            try:
                values = np.asarray(row, dtype=float)
            except ValueError:
                raise ValueError(f"Row {i} contains missing or nonnumeric values.") from None
            if not np.isfinite(values).all() or np.abs(values).max() > 1e7:
                raise ValueError(f"Check numeric range on row {i}.")
            if (values[0] < 1 or values[0] % 1 or (rows and values[0] != rows[0][0])
                    or values[1] != len(rows) + 1):
                raise ValueError(f"Row {i} must follow one engine in consecutive cycles starting at 1.")
            rows.append(values)
        if not rows:
            raise ValueError("Include at least one cycle.")
    except (UnicodeError, csv.Error) as exc:
        raise HTTPException(422, "Use a valid UTF-8 CSV file.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    x, context = ai.normalize(model.dataset, np.array(rows))
    history = model.predict(*model.windows(x, context))
    impacts = model.attribute(*model.windows(x, context, len(rows)))
    return dict(unit=int(rows[0][0]), history=history, impacts=impacts, version=model.version)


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
