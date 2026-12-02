"""CNN-HAR (Yang et al., IJCAI 2015).

Port of the WHAR Arena reference (src/whar_models/cnn_har/model.py), itself a
PyTorch port of the MatConvNet reference (jianboyang/CNNHAR, fcnn.m):
    conv(50,5x1)+relu+maxpool(4x1,2)+LRN
    conv(40,5x1)+relu+maxpool(4x1,2)+LRN
    conv(20,3x1)+relu+LRN
    conv(400,1xCsensors)+relu+LRN
    adaptive max-pool (1,1)  -> classifier

The WHAR reference adds adaptive temporal pooling so arbitrary window lengths
are supported; a strict fixed-window variant would drop it. ``extract`` returns
the pooled 400-dim feature.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseHARModel


class CNNHARBackbone(nn.Module):
    def __init__(self, in_ch, T, num_classes=0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.num_sensors = int(in_ch)
        self.conv1 = nn.Conv2d(1, 50, kernel_size=(5, 1), stride=(1, 1))
        self.pool1 = nn.MaxPool2d(kernel_size=(4, 1), stride=(2, 1))
        self.norm1 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)
        self.conv2 = nn.Conv2d(50, 40, kernel_size=(5, 1), stride=(1, 1))
        self.pool2 = nn.MaxPool2d(kernel_size=(4, 1), stride=(2, 1))
        self.norm2 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)
        self.conv3 = nn.Conv2d(40, 20, kernel_size=(3, 1), stride=(1, 1))
        self.norm3 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)
        self.conv4 = nn.Conv2d(20, 400, kernel_size=(1, self.num_sensors),
                               stride=(1, 1))
        self.norm4 = nn.LocalResponseNorm(size=5, alpha=1e-4 / 5.0, beta=0.75, k=1.0)
        self.relu = nn.ReLU(inplace=True)
        self.temporal_pool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):  # (B, C, T)
        x = x.permute(0, 2, 1).unsqueeze(1)          # (B,1,T,C)
        x = self.norm1(self.pool1(self.relu(self.conv1(x))))
        x = self.norm2(self.pool2(self.relu(self.conv2(x))))
        x = self.norm3(self.relu(self.conv3(x)))
        x = self.norm4(self.relu(self.conv4(x)))
        x = self.temporal_pool(x)                    # (B,400,1,1)
        return x.flatten(1)                          # (B,400)


class CNNHAR(BaseHARModel):
    name = "cnn_har"

    def __init__(self, in_ch, n_classes, T, **kwargs):
        super().__init__(in_ch, n_classes, T)
        self.backbone = CNNHARBackbone(in_ch, T)
        self.classifier = nn.Linear(400, n_classes)


build_cnn_har = CNNHAR
