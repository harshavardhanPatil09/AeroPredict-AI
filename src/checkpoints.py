"""Shared checkpoint I/O for CPU inference and the original AeroPredict file formats."""
import json
import math
import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from src.config import BASE, dataset
from src.model_factory import build_model


@contextmanager
def _staged(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_weights(state):
    if not isinstance(state, dict) or not state or any(
            not isinstance(v, torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Invalid or non-finite model weights")


def _check_calibration(meta):
    if not isinstance(meta, dict) or any(meta.get(k) != BASE[k] for k in ("window", "sensors", "cap")):
        raise ValueError("Saved calibration differs from model settings")
    margin = meta.get("margin")
    if not isinstance(margin, (float, int)) or not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid calibration margin")


def _check_hybrid(meta, subset, seed):
    if not isinstance(meta, dict) or meta.get("subset") != subset or meta.get("seed") != seed:
        raise ValueError("Incorrect hybrid dataset or seed")
    dataset(subset)
    params = meta.get("parameters")
    if not isinstance(params, dict) or type(params.get("window")) is not int or params["window"] < 1:
        raise ValueError("Invalid hybrid window")
    for flag in ("all_sensors", "capped", "regime"):
        if type(params.get(flag)) is not bool:
            raise ValueError(f"Invalid hybrid parameter: {flag}")
    if "sensors" in meta and meta["sensors"] != _sensors(params):
        raise ValueError("Hybrid sensor order differs from configuration")
    return params


def _sensors(params):
    return list(range(1, 22)) if params["all_sensors"] else BASE["sensors"]


def save_checkpoint(path, model, *, subset=None, seed=None, params=None, calibration=None):
    """Publish only complete files. New quantile snapshots embed their calibration."""
    path = Path(path)
    if not isinstance(model, torch.nn.Module):
        if path.suffix != ".json" or any(v is not None for v in (subset, seed, params, calibration)):
            raise ValueError("Expected an XGBoost JSON checkpoint")
        with _staged(path) as tmp:
            model.save_model(tmp)
        return
    if path.suffix != ".pt":
        raise ValueError("Expected a PyTorch .pt checkpoint")
    state = model.state_dict()
    _check_weights(state)
    payload = state
    if any(v is not None for v in (subset, seed, params)):
        if calibration is not None or type(seed) is not int or seed < 0:
            raise ValueError("Expected hybrid settings and an integer seed")
        payload = dict(state=state, subset=subset, seed=seed, parameters=params)
        _check_hybrid(payload, subset, seed)
        payload["sensors"] = _sensors(params)
    elif calibration is not None:
        _check_calibration(calibration)
        payload = dict(state=state, calibration=calibration)
    with _staged(path) as tmp:
        torch.save(payload, tmp)
    if calibration is not None:
        with _staged(path.with_name("calibration.json")) as tmp:
            tmp.write_text(json.dumps(calibration, indent=2))


def load_checkpoint(name, path, channels=None, *, context_size=0, subset=None, seed=None, threads=4):
    """Return (evaluation-ready model, metadata). Legacy state dictionaries remain supported."""
    path = Path(path)
    if name == "xgboost":
        tree = build_model(name, threads=threads)
        tree.load_model(path)
        return tree, {}
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        meta, state = {}, saved
        if name == "hybrid":
            params = _check_hybrid(saved, subset, seed)
            state = saved["state"]
            meta = {k: v for k, v in saved.items() if k != "state"}
            model = build_model(name, len(_sensors(params)), subset=subset, params=params)
        elif name == "quantile":
            if isinstance(saved, dict) and "calibration" in saved:
                meta, state = saved["calibration"], saved["state"]
            else:
                meta = json.loads(path.with_name("calibration.json").read_text())
            _check_calibration(meta)
            model = build_model(name, len(meta["sensors"]), cap=meta["cap"])
        else:
            model = build_model(name, channels, context_size=context_size)
        _check_weights(state)
        model.load_state_dict(state, strict=True)
    except (RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError, ValueError) as exc:
        raise ValueError(f"Cannot load {path.name}: {exc}") from exc
    return model.eval(), meta
