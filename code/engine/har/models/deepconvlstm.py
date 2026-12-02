"""DeepConvLSTM (Ordonez & Roggen, Sensors 2016).

Port of the WHAR Arena reference (src/whar_models/deepconv_lstm/model.py), which
follows the STRCWearlab/DeepConvLSTM notebook: 4 Conv2D layers (64 filters,
kernel 5x1, ReLU) -> 2 LSTM layers (128 units) -> classification from the last
time step.

``extract`` returns the last LSTM hidden state (B, 128).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseHARModel


class DeepConvLSTMBackbone(nn.Module):
    def __init__(self, in_ch, T, nb_filters=64, filter_width=5,
                 num_conv_layers=4, num_lstm_layers=2, nb_units_lstm=128):
        super().__init__()
        self.in_ch = int(in_ch)
        self.T = int(T)
        self.nb_channels = int(in_ch)
        self.nb_filters = int(nb_filters)

        conv_layers = []
        cin = 1
        for _ in range(num_conv_layers):
            conv_layers += [nn.Conv2d(cin, nb_filters, kernel_size=(filter_width, 1),
                                      stride=(1, 1)),
                            nn.ReLU(inplace=True)]
            cin = nb_filters
        self.conv = nn.Sequential(*conv_layers)

        lstms = []
        for idx in range(num_lstm_layers):
            input_size = self.nb_channels * nb_filters if idx == 0 else nb_units_lstm
            lstms.append(nn.LSTM(input_size=input_size, hidden_size=nb_units_lstm,
                                 batch_first=True))
        self.lstm_layers = nn.ModuleList(lstms)
        self.nb_units_lstm = int(nb_units_lstm)

    def forward(self, x):  # (B, C, T)
        x = x.permute(0, 2, 1).unsqueeze(1)          # (B,1,T,C)
        x = self.conv(x)                             # (B,F,T',C)
        seq = x.shape[2]
        x = x.permute(0, 2, 1, 3)                    # (B,T',F,C)
        x = x.reshape(-1, seq, self.nb_filters * self.nb_channels)
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        return x[:, -1, :]                           # (B,128)


class DeepConvLSTM(BaseHARModel):
    name = "deepconvlstm"

    def __init__(self, in_ch, n_classes, T, nb_filters=64, filter_width=5,
                 num_conv_layers=4, num_lstm_layers=2, nb_units_lstm=128, **kwargs):
        super().__init__(in_ch, n_classes, T)
        self.backbone = DeepConvLSTMBackbone(
            in_ch, T, nb_filters=nb_filters, filter_width=filter_width,
            num_conv_layers=num_conv_layers, num_lstm_layers=num_lstm_layers,
            nb_units_lstm=nb_units_lstm)
        self.classifier = nn.Linear(nb_units_lstm, n_classes)


build_deepconvlstm = DeepConvLSTM
