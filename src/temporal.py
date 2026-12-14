"""Sequence regressors using right-aligned, masked sensor histories."""
import torch
from torch import nn

VARIANTS = {"GRU": "gru", "CNN-GRU": "cnn_gru", "CNN-GRU + attention": "attention"}


class TemporalRegressor(nn.Module):
    def __init__(self, channels, variant, context_size=0):
        super().__init__()
        if variant not in VARIANTS.values():
            raise ValueError(variant)
        self.conv = None if variant == "gru" else nn.Sequential(
            nn.ConstantPad1d((2, 0), 0), nn.Conv1d(channels, 32, 3), nn.ReLU())
        self.gru = nn.GRU(32 if self.conv else channels, 48, batch_first=True)
        self.attention = nn.Linear(48, 1) if variant == "attention" else None
        self.context = nn.Sequential(nn.Linear(context_size, 8), nn.ReLU()) if context_size else None
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(56 if context_size else 48, 32),
                                  nn.ReLU(), nn.Linear(32, 1), nn.Softplus())

    def forward(self, x, mask, settings=None):
        # Gather valid readings first so padding never updates a useful state.
        length = mask.sum(1)
        t = torch.arange(x.size(1), device=x.device)
        batch = torch.arange(len(x), device=x.device)
        seq = x[batch[:, None], (t - length[:, None]) % x.size(1)]
        if self.conv is not None:
            seq = self.conv(seq.transpose(1, 2)).transpose(1, 2)
        states, _ = self.gru(seq)
        if self.attention is None:
            summary = states[batch, length - 1]
        else:
            scores = self.attention(states).squeeze(-1).masked_fill(t >= length[:, None], -torch.inf)
            summary = (states * scores.softmax(1).unsqueeze(-1)).sum(1)
        if self.context is not None:
            summary = torch.cat((summary, self.context(settings)), dim=1)
        return self.head(summary).flatten()
