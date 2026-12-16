"""Shared input contract for dashboard and command-line prediction."""
import csv
import io

import numpy as np

MAX_BYTES = 512 * 1024
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3",
           *(f"s{i}" for i in range(1, 22))]


def parse_csv(body):
    if len(body) > MAX_BYTES:
        raise ValueError("CSV must be at most 512 KB.")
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
        raise ValueError("Use a valid UTF-8 CSV file.") from exc
    return np.array(rows)
