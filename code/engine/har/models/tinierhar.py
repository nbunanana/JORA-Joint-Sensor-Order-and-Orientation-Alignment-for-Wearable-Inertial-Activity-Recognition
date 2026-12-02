"""TinierHAR backbone (direct port of the reference implementations).

Reference: https://github.com/zhaxidele/TinierHAR (models/TinierHAR.py) and the
whar-models port (src/whar_models/tinierhar/tinierhar_model.py), which agree.
Default config: nb_conv_blocks=4, nb_filters=4, nb_units_gru=16, drop_prob=0.3.

Structure: depthwise-separable Conv2D blocks (first two with stride-2 max-pool,
residual shortcuts) -> bidirectional GRU -> attention-style temporal pooling.
``extract`` returns the attention-pooled (B, 2*nb_units_gru) vector.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseHARModel


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        padding = (dilation * (kernel_size - 1) + 1) // 2
        self.depthwise = nn.Conv2d(in_channels, in_channels, (kernel_size, 1),
                                   padding=(padding, 0), dilation=(dilation, 1),
                                   groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, (1, 1))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1,
                 use_maxpool=True, shortcut=True):
        super().__init__()
        self.use_maxpool = use_maxpool
        self.shortcut = shortcut
        layers = [DepthwiseSeparableConv(in_channels, out_channels, kernel_size, dilation),
                  nn.BatchNorm2d(out_channels), nn.ReLU()]
        if use_maxpool:
            layers.append(nn.MaxPool2d((2, 1)))
        self.conv = nn.Sequential(*layers)
        self.f_shortcut = self._create_shortcut(in_channels, out_channels)

    def _create_shortcut(self, in_channels, out_channels):
        layers = []
        if in_channels != out_channels:
            layers += [nn.Conv2d(in_channels, out_channels, (1, 1)),
                       nn.BatchNorm2d(out_channels)]
        if self.use_maxpool:
            layers.append(nn.MaxPool2d((2, 1)))
        return nn.Sequential(*layers) if layers else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.f_shortcut(x) if self.shortcut else self.conv(x)


class TinierHARBackbone(nn.Module):
    def __init__(self, in_ch, T, nb_conv_blocks=4, nb_filters=4, nb_units_gru=16,
                 drop_prob=0.3):
        super().__init__()
        self.in_ch = int(in_ch)
        self.seq_length = int(T)
        self.nb_filters = int(nb_filters)
        self.nb_units_gru = int(nb_units_gru)

        blocks = [
            ConvBlock(1, nb_filters, kernel_size=5, use_maxpool=True, shortcut=True),
            ConvBlock(nb_filters, 2 * nb_filters, kernel_size=5, use_maxpool=True,
                      shortcut=True),
        ]
        for _ in range(nb_conv_blocks):
            blocks.append(ConvBlock(2 * nb_filters, 2 * nb_filters, kernel_size=5,
                                    use_maxpool=False, shortcut=True))
        self.conv_blocks = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.randn(1, 1, self.seq_length, self.in_ch)
            out = self.conv_blocks(dummy)
            gru_input_dim = out.size(1) * out.size(3)

        self.gru = nn.GRU(input_size=gru_input_dim, hidden_size=nb_units_gru,
                          bidirectional=True, batch_first=True)
        self.attention = nn.Linear(2 * nb_units_gru, 1)
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, x):  # (B, C, T)
        x = x.permute(0, 2, 1).unsqueeze(1)      # (B,1,T,C)
        x = self.conv_blocks(x)                  # (B,C',T',C)
        b, c, t, cin = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, -1)   # (B,T',C'*C)
        x = self.dropout(x)
        x, _ = self.gru(x)                       # (B,T',2H)
        attn = torch.softmax(self.attention(x), dim=1)
        return torch.sum(attn * x, dim=1)        # (B,2H)


class TinierHAR(BaseHARModel):
    name = "tinierhar"

    def __init__(self, in_ch, n_classes, T, nb_conv_blocks=4, nb_filters=4,
                 nb_units_gru=16, drop_prob=0.3, **kwargs):
        super().__init__(in_ch, n_classes, T)
        self.backbone = TinierHARBackbone(
            in_ch, T, nb_conv_blocks=nb_conv_blocks, nb_filters=nb_filters,
            nb_units_gru=nb_units_gru, drop_prob=drop_prob)
        self.classifier = nn.Linear(2 * nb_units_gru, n_classes)


build_tinierhar = TinierHAR
