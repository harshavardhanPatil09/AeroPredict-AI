"""Causal multi-scale CNN with recurrent, attention and skip paths."""
import torch
from torch import nn


class Hybrid(nn.Module):
    def __init__(self, channels, p, multi):
        super().__init__()
        h, f, k = p["hidden"], p["filters"], p["kernel"]
        kernels = [k, k+2] if p["multiscale"] else [k]
        self.paths = nn.ModuleList([
            nn.Sequential(nn.ConstantPad1d((width-1, 0), 0), nn.Conv1d(channels, f, width), nn.SiLU())
            for width in kernels] if f else [])
        self.gru = nn.GRU(len(self.paths)*f if f else channels, h, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.attention = nn.Linear(h, 1) if p["attention"] else None
        self.skip = nn.Linear(channels, h, bias=False) if p["residual"] else None
        self.context = nn.Sequential(nn.Linear(3, 8), nn.SiLU()) if multi and p["context"] else None
        self.head = nn.Sequential(nn.Linear(h+(8 if self.context else 0), 32),
                                  nn.SiLU(), nn.Dropout(p["dropout"]), nn.Linear(32, 4))

    def forward(self, x, mask, settings):
        seq = torch.cat([layer(x.transpose(1, 2)) for layer in self.paths], 1).transpose(1, 2) if self.paths else x
        states = self.norm(self.gru(seq)[0])
        last = states[torch.arange(len(x)), mask.sum(1)-1]
        if self.attention is not None:
            logits = self.attention(states).squeeze(-1).masked_fill(~mask, -torch.inf)
            last = (last + (states * logits.softmax(1).unsqueeze(-1)).sum(1)) / 2
        if self.skip is not None:
            last = last + self.skip((x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
        if self.context is not None:
            last = torch.cat([last, self.context(settings)], dim=1)
        # Ordered lower/median/upper quantiles plus a separate point estimate.
        raw = self.head(last)
        point = torch.nn.functional.softplus(raw[:, :1])
        quantiles = torch.nn.functional.softplus(raw[:, 1:]).cumsum(1)
        return torch.cat([point, quantiles], dim=1) * 100
