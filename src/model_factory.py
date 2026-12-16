"""Construct the architectures used by training, replay and checkpoint evaluation."""
from src.config import BASE, dataset
from src.hybrid import Hybrid
from src.models import LifeEstimator
from src.temporal import TemporalRegressor, VARIANTS


def build_model(name, channels=None, *, context_size=0, subset=None, params=None,
                cap=None, threads=4):
    if name == "xgboost":
        import xgboost as xgb
        return xgb.Booster({"nthread": threads})
    if not isinstance(channels, int) or channels < 1:
        raise ValueError("Expected a positive sensor count")
    if context_size and name not in VARIANTS.values():
        raise ValueError("Only temporal variants accept an explicit context size")
    if name == "lstm":
        return LifeEstimator(channels)
    if name in VARIANTS.values():
        return TemporalRegressor(channels, name, context_size)
    if name == "quantile":
        from src.uncertainty import QuantileGRU
        return QuantileGRU(channels, BASE["cap"] if cap is None else cap)
    if name == "hybrid":
        if params is None or subset is None:
            raise ValueError("Hybrid models require a dataset and parameters")
        return Hybrid(channels, params, dataset(subset).multi_condition)
    raise ValueError(f"Unknown model: {name}")
