"""FD001 quantile regression and engine-level calibration."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path("artifacts/reliability")


def load_split(name):
    with np.load(f"data/processed/{name}.npz") as file:
        return dict(file)


def encode(x, mask, missing=None):
    """Forward-fill only within this window. Zero is the training mean."""
    valid = mask[..., None]
    observed = valid & torch.isfinite(x)
    if missing is not None:
        observed = observed & ~missing
    time = torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]
    last = (time * observed).cummax(1).values
    padded = torch.cat([torch.zeros_like(x[:, :1]), x], dim=1)
    filled = padded.gather(1, last) * valid
    return torch.cat([filled, observed.float()], dim=-1)


class QuantileGRU(nn.Module):
    def __init__(self, channels, cap):
        super().__init__()
        self.cap = cap
        self.conv = nn.Sequential(nn.ConstantPad1d((2, 0), 0), nn.Conv1d(2*channels, 24, 3), nn.SiLU())
        self.gru = nn.GRU(24, 32, batch_first=True)
        self.attention = nn.Linear(32, 1)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 4))

    def forward(self, encoded, mask):
        length = mask.sum(1)
        t = torch.arange(mask.size(1), device=mask.device)
        seq = encoded[torch.arange(len(mask), device=mask.device)[:, None],
                      (t - length[:, None]) % mask.size(1)]
        hidden, _ = self.gru(self.conv(seq.transpose(1, 2)).transpose(1, 2))
        scores = self.attention(hidden).squeeze(-1).masked_fill(t >= length[:, None], -torch.inf)
        summary = (hidden * scores.softmax(1).unsqueeze(-1)).sum(1)
        # Four nonnegative spacings partition [0, cap] around three quantiles.
        return self.head(summary).softmax(1)[:, :3].cumsum(1).clamp(max=1) * self.cap


def pinball(pred, y):
    delta = y[:, None] - pred
    q = pred.new_tensor([.05, .5, .95])
    return torch.maximum(q * delta, (q - 1) * delta).mean()


def endpoints(data, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero(data["engine"] == unit))
                     for unit in np.unique(data["engine"])])


def correction(pred, y, alpha=.1):
    # Conservative split conformal intervals, never shrink the fitted band.
    rank = math.ceil((len(y) + 1) * (1 - alpha))
    if not 1 <= rank <= len(y):
        raise ValueError("Insufficient independent calibration engines")
    scores = np.maximum(pred[:, 0] - y, y - pred[:, 2])
    return max(0., float(np.sort(scores)[rank - 1]))


def bounds(pred, margin, cap):
    result = pred.copy()
    result[:, 0] = np.maximum(0, pred[:, 0] - margin)
    result[:, 2] = np.minimum(cap, pred[:, 2] + margin)
    return result


def restore():
    meta = json.loads((ROOT / "calibration.json").read_text())
    model = QuantileGRU(len(meta["sensors"]), meta["cap"])
    model.load_state_dict(torch.load(ROOT / "quantiles.pt", map_location="cpu", weights_only=True))
    return model.eval(), meta
