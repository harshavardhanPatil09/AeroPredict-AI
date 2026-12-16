"""Evaluation for aligned engine cycles. Coverage is a fraction, PHM is a sum."""
import numpy as np


def _vectors(*values):
    arrays = [np.asarray(v, dtype=float) for v in values]
    if any(a.ndim != 1 or not a.size or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Expected nonempty, aligned vectors")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite evaluation input")
    return arrays


def metrics(actual, predicted):
    """Positive bias means overestimation. Late failure predictions cost more."""
    actual, predicted = _vectors(actual, predicted)
    error = predicted - actual
    with np.errstate(over="raise", invalid="raise"):
        try:
            penalty = np.expm1(np.where(error < 0, -error / 13, error / 10))
            return {"RMSE": float(np.sqrt(np.mean(error**2))),
                    "MAE": float(np.abs(error).mean()), "Bias": float(error.mean()),
                    "PHM": float(penalty.sum())}
        except FloatingPointError as exc:
            raise ValueError("Evaluation exceeds numeric range") from exc


def interval_metrics(actual, low, high):
    actual, low, high = _vectors(actual, low, high)
    if (low > high).any():
        raise ValueError("Lower bound exceeds upper bound")
    hits = int(((low <= actual) & (actual <= high)).sum())
    return {"hits": hits, "coverage": hits / len(actual), "width": float((high - low).mean())}


def hybrid_metrics(actual, output, cap, *, capped):
    """Keep the full-life selection score separate from the training target."""
    actual = np.asarray(actual, dtype=float)
    output = np.asarray(output, dtype=float)
    if output.shape != (actual.size, 4) or (np.diff(output[:, 1:], axis=1) < 0).any():
        raise ValueError("Expected a point and three ordered quantiles per cycle")
    if not np.isfinite(output).all():
        raise ValueError("Non-finite hybrid output")
    point, low, _, high = output.T
    limited = np.minimum(actual, cap)
    full = metrics(actual, point)
    interval = interval_metrics(limited if capped else actual, low, high)
    return dict(rmse=full["RMSE"], mae=full["MAE"], bias=full["Bias"],
                capped_rmse=metrics(limited, point)["RMSE"],
                raw_coverage=interval["coverage"], raw_width=interval["width"])
