"""Both regressors use only observed sensor readings from the same window."""
import numpy as np
import torch
from torch import nn


def features(x, mask):
    """Per channel: latest reading, mean, variance, slope and last change."""
    valid = mask[..., None]
    n = valid.sum(axis=1)
    mean = (x * valid).sum(axis=1) / n
    centered = (x - mean[:, None]) * valid
    variance = (centered ** 2).sum(axis=1) / n
    time = np.arange(1 - x.shape[1], 1)[None, :, None] + (n[:, None] - 1) / 2
    slope = (time * centered).sum(axis=1) / np.maximum((time**2 * valid).sum(axis=1), 1e-12)
    change = np.where(n > 1, x[:, -1] - x[:, -2], 0)
    return np.hstack([x[:, -1], mean, variance, slope, change]).astype("float32")


class LifeEstimator(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = nn.LSTM(channels, 64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.second = nn.LSTM(64, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus())

    def forward(self, x, mask):
        # Move left padding behind the observations, then read the last real state.
        length = mask.sum(1)
        steps = torch.arange(x.size(1), device=x.device)
        index = (steps - length[:, None]) % x.size(1)
        batch = torch.arange(len(x), device=x.device)
        sequence = x[batch[:, None], index]
        hidden, _ = self.first(sequence)
        hidden, _ = self.second(self.dropout(hidden))
        return self.head(hidden[batch, length - 1]).flatten()


def metrics(actual, predicted):
    error = np.asarray(predicted, dtype=float) - actual
    return {"RMSE": float(np.sqrt(np.mean(error**2))),
            "MAE": float(np.abs(error).mean()), "Bias": float(error.mean()),
            "PHM": float(np.expm1(np.where(error < 0, -error / 13, error / 10)).sum())}
