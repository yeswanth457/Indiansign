"""
SPOTER (Sign POse-based TransformER) Classifier for RT-STAMP-SLR.
Adapted from maty-bohacek/spoter (Bohacek & Hruz, WACVW 2022, Apache-2.0)
for 266-D MediaPipe hand/motion/validity temporal sequences [B, T, D].
"""

import copy
from typing import Optional
import torch
import torch.nn as nn


def _get_clones(mod: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(mod) for _ in range(n)])


class SPOTERTransformerDecoderLayer(nn.TransformerDecoderLayer):
    """Decoder layer omitting redundant self-attention on the single class query."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, activation: str):
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> torch.Tensor:
        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(
            tgt,
            memory,
            memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class SPOTERClassifier(nn.Module):
    """SPOTER Sign Pose-based Transformer over [B, T, D] landmark sequences."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        d_model: int = 108,
        nhead: int = 6,
        num_layers: int = 3,
        max_len: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.class_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=256,
            dropout=dropout,
            batch_first=True,
        )
        custom_decoder = SPOTERTransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            dropout=dropout,
            activation="relu",
        )
        self.transformer.decoder.layers = _get_clones(custom_decoder, num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.proj(x) + self.pos_embed[:, :t, :]
        query = self.class_query.expand(b, -1, -1)
        pad_mask = (mask < 0.5) if mask is not None else None
        out = self.transformer(
            src=h,
            tgt=query,
            src_key_padding_mask=pad_mask,
            memory_key_padding_mask=pad_mask,
        )
        return self.classifier(out.squeeze(1))
