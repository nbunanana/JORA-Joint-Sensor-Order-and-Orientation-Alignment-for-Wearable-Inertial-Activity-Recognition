"""TinyHAR backbone (faithful re-implementation of the WHAR Arena reference).

Reference: https://github.com/teco-kit/whar-models  (src/whar_models/tinyhar/model.py)
which is a 1:1 port of the official https://github.com/teco-kit/ISWC22-HAR
``models/TinyHAR.py`` (the official repo README states "How to use: TBD" and has
no LICENSE file -- see runs/BASELINE_REPORT.md).

Structure (default config of the WHAR reference):
    PART 1  individual conv subnet, 4 Conv2d layers, kernels [5,5,3,3],
            stride 2 on layers 0 & 2, ReLU + BatchNorm
            input (B,1,T,C) -> (B,F,T/4,C), F = filter_num
    PART 2  cross-channel self-attention ("attn"), applied per time step
    PART 3  cross-channel fusion FC  -> (B, T/4, 2F)
    PART 4  temporal interaction = GRU(2F -> 2F)
    PART 5  temporal aggregation = FC over flattened (T/4 * 2F) -> 2F
    PART 6  linear prediction

``extract`` returns the PART-5 representation (B, 2F); ``head`` is the PART-6
linear layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseHARModel


# --------------------------------------------------------------------------- #
# Building blocks (verbatim ports of the reference implementation)
# --------------------------------------------------------------------------- #
class SelfAttentionInteraction(nn.Module):
    """Cross-channel scaled dot-product interaction (per time step)."""

    def __init__(self, sensor_channel, n_channels):
        super().__init__()
        self.query = nn.Linear(n_channels, n_channels, bias=False)
        self.key = nn.Linear(n_channels, n_channels, bias=False)
        self.value = nn.Linear(n_channels, n_channels, bias=False)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        # x: (B, C, F)  -- per time step
        f, g, h = self.query(x), self.key(x), self.value(x)
        beta = F.softmax(torch.bmm(f, g.permute(0, 2, 1).contiguous()), dim=1)
        o = self.gamma * torch.bmm(h.permute(0, 2, 1).contiguous(), beta) \
            + x.permute(0, 2, 1).contiguous()
        return o.permute(0, 2, 1).contiguous()


class TransformerInteraction(nn.Module):
    """Transformer encoder block across the sensor-channel dimension."""

    def __init__(self, sensor_channel, dim, depth=1, heads=4, dim_head=16,
                 mlp_dim=16, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            ff = nn.Sequential(
                nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
            )
            self.layers.append(nn.ModuleList([nn.LayerNorm(dim), attn,
                                              nn.LayerNorm(dim), ff]))

    def forward(self, x):
        for ln1, attn, ln2, ff in self.layers:
            a, _ = attn(ln1(x), ln1(x), ln1(x), need_weights=False)
            x = x + a
            x = x + ff(ln2(x))
        return x


class Identity(nn.Module):
    def __init__(self, sensor_channel=None, filter_num=None):
        super().__init__()

    def forward(self, x):
        return x


class FilterWeightedAggregation(nn.Module):
    def __init__(self, sensor_channel, n_channels):
        super().__init__()
        self.value_projection = nn.Linear(n_channels, n_channels)
        self.value_activation = nn.ReLU()
        self.weight_projection = nn.Linear(n_channels, n_channels)
        self.weighs_activation = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):  # (B, C, F)
        weights = self.softmax(self.weighs_activation(self.weight_projection(x)))
        values = self.value_activation(self.value_projection(x))
        return torch.sum(torch.mul(values, weights), dim=1)


class NaiveWeightedAggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.fc(x).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        return torch.sum(weights_att * x, 1)


class WeightedAggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.weight_projection = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.weighs_activation(self.weight_projection(x))
        out = self.fc(x).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        return torch.sum(weights_att * x, 1)


class FC(nn.Module):
    def __init__(self, channel_in, channel_out):
        super().__init__()
        self.fc = nn.Linear(channel_in, channel_out)

    def forward(self, x):
        return self.fc(x)


class TemporalGRU(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.rnn = nn.GRU(filter_num, filter_num, 1, bidirectional=False, batch_first=True)

    def forward(self, x):
        outputs, _ = self.rnn(x)
        return outputs


class TemporalLSTM(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super().__init__()
        self.lstm = nn.LSTM(filter_num, filter_num, batch_first=True)

    def forward(self, x):
        outputs, _ = self.lstm(x)
        return outputs


class TemporalWeightedAggregation(nn.Module):
    def __init__(self, sensor_channel, hidden_dim):
        super().__init__()
        self.fc_1 = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh()
        self.fc_2 = nn.Linear(hidden_dim, 1, bias=False)
        self.sm = nn.Softmax(dim=1)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        out = self.weighs_activation(self.fc_1(x))
        out = self.fc_2(out).squeeze(2)
        weights_att = self.sm(out).unsqueeze(2)
        context = torch.sum(weights_att * x, 1)
        return x[:, -1, :] + self.gamma * context


CROSS_CHANNEL_INTERACTION = {
    "attn": SelfAttentionInteraction,
    "transformer": TransformerInteraction,
    "identity": Identity,
}
CROSS_CHANNEL_AGGREGATION = {
    "filter": FilterWeightedAggregation,
    "naive": NaiveWeightedAggregation,
    "naive2": WeightedAggregation,
    "FC": FC,
}
TEMPORAL_INTERACTION = {
    "gru": TemporalGRU,
    "lstm": TemporalLSTM,
    "identity": Identity,
}
TEMPORAL_AGGREGATION = {
    "FC": FC,
    "naive": NaiveWeightedAggregation,
    "tnaive": TemporalWeightedAggregation,
    "identity": Identity,
}


# --------------------------------------------------------------------------- #
# Backbone
# --------------------------------------------------------------------------- #
class TinyHARBackbone(nn.Module):
    """Returns the fused feature vector (B, 2F) after temporal aggregation."""

    def __init__(self, in_ch, T, filter_num=32, nb_conv_layers=4,
                 cross_channel_interaction_type="attn",
                 cross_channel_aggregation_type="FC",
                 temporal_info_interaction_type="gru",
                 temporal_info_aggregation_type="FC",
                 dropout=0.1):
        super().__init__()
        self.in_ch = int(in_ch)
        self.T = int(T)
        self.filter_num = int(filter_num)

        # ---- PART 1: individual convolution subnet -------------------------
        filter_num_list = [1] + [filter_num] * nb_conv_layers
        filter_size_list = [5, 5, 3, 3][:nb_conv_layers]
        layers = []
        for i in range(nb_conv_layers):
            cin, cout = filter_num_list[i], filter_num_list[i + 1]
            stride = (1, 1) if i % 2 == 1 else (2, 1)
            layers.append(nn.Sequential(
                nn.Conv2d(cin, cout, (filter_size_list[i], 1), stride),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(cout),
            ))
        self.layers_conv = nn.ModuleList(layers)

        # ---- PART 2/3: cross-channel interaction + fusion ------------------
        self.channel_interaction_type = cross_channel_interaction_type
        self.channel_interaction = CROSS_CHANNEL_INTERACTION[
            cross_channel_interaction_type](in_ch, filter_num)
        self.channel_aggregation_type = cross_channel_aggregation_type
        if cross_channel_aggregation_type == "FC":
            self.channel_fusion = FC(in_ch * filter_num, 2 * filter_num)
        else:
            self.channel_fusion = CROSS_CHANNEL_AGGREGATION[
                cross_channel_aggregation_type](in_ch, 2 * filter_num)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # ---- PART 4/5: temporal interaction + aggregation ------------------
        self.temporal_interaction_type = temporal_info_interaction_type
        self.temporal_interaction = TEMPORAL_INTERACTION[
            temporal_info_interaction_type](in_ch, 2 * filter_num)

        downsampling_length = self._downsampled_length(T, in_ch)
        self.downsampling_length = downsampling_length

        self.temporal_aggregation_type = temporal_info_aggregation_type
        if temporal_info_aggregation_type == "FC":
            self.flatten = nn.Flatten()
            self.temporal_fusion = FC(downsampling_length * 2 * filter_num, 2 * filter_num)
        else:
            self.temporal_fusion = TEMPORAL_AGGREGATION[
                temporal_info_aggregation_type](in_ch, 2 * filter_num)

    def _downsampled_length(self, T, C):
        x = torch.zeros(1, 1, T, C)
        for layer in self.layers_conv:
            x = layer(x)
        return int(x.shape[2])

    def forward(self, x):  # x: (B, C, T)
        x = x.permute(0, 2, 1).unsqueeze(1)          # (B,1,T,C)
        for layer in self.layers_conv:
            x = layer(x)                             # (B,F,T',C)
        x = x.permute(0, 3, 2, 1)                    # (B,C,T',F)

        # ---- cross-channel interaction (vectorised over time) --------------
        # Equivalent to the reference per-time-step loop, applied on dim=1 (C).
        if self.channel_interaction_type == "attn":
            f_ = self.channel_interaction.query(x)   # (B,C,T',F)
            g_ = self.channel_interaction.key(x)
            h_ = self.channel_interaction.value(x)
            f_ = f_.permute(0, 2, 1, 3)               # (B,T',C,F)
            g_ = g_.permute(0, 2, 1, 3)
            h_ = h_.permute(0, 2, 1, 3)
            beta = F.softmax(torch.matmul(f_, g_.transpose(-1, -2)), dim=-1)  # (B,T',C,C)
            o = self.channel_interaction.gamma * torch.matmul(h_.transpose(-1, -2), beta) \
                + x.permute(0, 2, 3, 1)               # (B,T',F,C)
            x = o.permute(0, 3, 1, 2)                 # (B,C,T',F)
        else:
            x = torch.stack(
                [self.channel_interaction(x[:, :, t, :]) for t in range(x.shape[2])],
                dim=2)                                # (B,C,T',F)

        x = self.dropout(x)

        # ---- cross-channel fusion -----------------------------------------
        if self.channel_aggregation_type == "FC":
            x = x.permute(0, 2, 1, 3)                 # (B,T',C,F)
            x = x.reshape(x.shape[0], x.shape[1], -1)  # (B,T',C*F)
            x = self.activation(self.channel_fusion(x))   # (B,T',2F)
        else:
            x = torch.stack(
                [self.channel_fusion(x[:, :, :, t]) for t in range(x.shape[3])],
                dim=2)                                # (B,2F,T')
            x = x.permute(0, 2, 1)                    # (B,T',2F)
            x = self.activation(x)

        # ---- temporal interaction + aggregation ---------------------------
        x = self.temporal_interaction(x)
        if self.temporal_aggregation_type == "FC":
            x = self.flatten(x)
            x = self.activation(self.temporal_fusion(x))   # (B,2F)
        else:
            x = self.temporal_fusion(x)
        return x


class TinyHAR(BaseHARModel):
    name = "tinyhar"

    def __init__(self, in_ch, n_classes, T, filter_num=32,
                 cross_channel_aggregation_type="FC", dropout=0.1, **kwargs):
        super().__init__(in_ch, n_classes, T)
        self.backbone = TinyHARBackbone(
            in_ch, T, filter_num=filter_num,
            cross_channel_aggregation_type=cross_channel_aggregation_type,
            dropout=dropout, **kwargs)
        self.classifier = nn.Linear(2 * filter_num, n_classes)


build_tinyhar = TinyHAR
