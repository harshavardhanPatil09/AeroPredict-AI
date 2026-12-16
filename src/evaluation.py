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


def validation_scores(model, target, *, detailed=False):
    """Score the same validation engines and model outputs in both clients."""
    from src.config import BASE
    from src.data_loading import recordings, validation_rows

    if target not in ("capped", "full"):
        raise ValueError("Expected capped or full remaining life")
    histories = []
    truth = []
    if model.hybrid or model.calibrated:
        for values, context in recordings(model.dataset).values():
            histories.extend(model.predict(*model.windows(values, context)))
            truth.extend(range(len(values) - 1, -1, -1))
    else:
        # Keep the original baseline batch size and scaler, without using training labels.
        import torch
        batches = []
        for rows in validation_rows(model.dataset).values():
            x, mask, _ = model.windows(*model.normalize(rows))
            batches.append((x, mask))
            truth.extend(range(len(rows) - 1, -1, -1))
        x, mask = (torch.cat(items) for items in zip(*batches))
        for values, valid in zip(x.split(256), mask.split(256)):
            histories.extend(model.predict(values, valid))

    actual = np.asarray(truth)
    if target == "capped":
        actual = np.minimum(actual, BASE["cap"])
    low, estimates, high = zip(*histories)
    scores = metrics(actual, estimates)
    if detailed:
        if model.calibrated and target == "capped":
            scores.update(interval_metrics(actual, low, high))
        return dict(model=model.name, dataset=model.dataset, split="validation",
                    target=target, cycles=len(actual), **scores)
    return scores
