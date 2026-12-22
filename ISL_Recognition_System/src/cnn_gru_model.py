"""
CNN-GRU Spatiotemporal Hybrid Model for RT-STAMP-SLR.
CNN extracts local spatial/temporal patterns across landmark features;
GRU models sequential motion dynamics across frames.
"""

import torch
import torch.nn as nn


class CNNGRUClassifier(nn.Module):
    """1D Temporal CNN + 2-layer GRU classifier over landmark sequences."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        conv_channels: int = 128,
        gru_hidden: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
        )

        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, gru_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(gru_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: [B, T, D]
        mask: [B, T] (1.0 for real frames, 0.0 for padded)
        """
        # Conv1d expects [B, D, T]
        c = self.conv_block(x.transpose(1, 2)).transpose(1, 2)
        gru_out, _ = self.gru(c)  # [B, T, H]

        if mask is not None:
            m = mask.unsqueeze(-1)  # [B, T, 1]
            denom = m.sum(dim=1).clamp(min=1.0)
            mean_pool = (gru_out * m).sum(dim=1) / denom
            lengths = mask.sum(dim=1).long().clamp(min=1) - 1
            batch_idx = torch.arange(gru_out.size(0), device=gru_out.device)
            last_hidden = gru_out[batch_idx, lengths]
        else:
            mean_pool = gru_out.mean(dim=1)
            last_hidden = gru_out[:, -1, :]

        pooled = torch.cat([mean_pool, last_hidden], dim=-1)
        return self.classifier(pooled)
