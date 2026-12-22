"""
Multilayer Perceptron (MLP) Baseline Model for RT-STAMP-SLR.
Classifies pooled sequence features (masked mean + max) on the exact same
signer-independent split for fair comparison against CNN-GRU.
"""

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Fixed-length pooled-feature MLP baseline."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is not None:
            m = mask.unsqueeze(-1)
            denom = m.sum(dim=1).clamp(min=1.0)
            mean_pool = (x * m).sum(dim=1) / denom
            masked_x = x.masked_fill(m < 0.5, -1e4)
            max_pool = masked_x.max(dim=1).values
        else:
            mean_pool = x.mean(dim=1)
            max_pool = x.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.net(pooled)
