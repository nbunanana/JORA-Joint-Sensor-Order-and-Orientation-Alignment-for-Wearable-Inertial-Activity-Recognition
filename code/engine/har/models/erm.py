"""ERM: the standard empirical-risk-minimisation supervised baseline.

Same backbone as TinyHAR (individual conv subnet -> cross-channel interaction ->
cross-channel fusion -> temporal GRU), but the temporal read-out is a plain
mean-pool over time followed by a linear layer: no temporal-attention / gamma
gating. Trained with unweighted cross-entropy -- i.e. the vanilla supervised
counterpart used as a domain-generalisation baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseHARModel
from .tinyhar import TinyHARBackbone


class ERMBackbone(nn.Module):
    def __init__(self, in_ch, T, filter_num=32, dropout=0.1):
        super().__init__()
        # temporal aggregation "identity" -> returns the sequence (B, T', 2F)
        self.tiny = TinyHARBackbone(in_ch, T, filter_num=filter_num,
                                    temporal_info_aggregation_type="identity",
                                    dropout=dropout)

    def forward(self, x):
        seq = self.tiny(x)          # (B, T', 2F)
        return seq.mean(dim=1)      # (B, 2F)


class ERM(BaseHARModel):
    name = "erm"

    def __init__(self, in_ch, n_classes, T, filter_num=32, dropout=0.1, **kwargs):
        super().__init__(in_ch, n_classes, T)
        self.backbone = ERMBackbone(in_ch, T, filter_num=filter_num, dropout=dropout)
        self.classifier = nn.Linear(2 * filter_num, n_classes)


build_erm = ERM
