"""Backbone/head-separated HAR models with a unified, pluggable interface.

Every neural model exposes the SAME public contract::

    model = build_base('tinyhar', in_ch, n_classes, T=T)
    feats  = model.extract(x)        # (B, D)   intermediate representation
    logits = model.head(feats)       # (B, K)   classification logits
    logits = model(x)                # == head(extract(x))

Additional capabilities (task 2):
    * freeze / unfreeze backbone, head, or everything
    * insert arbitrary modules between backbone and head (``insert_plugin``)
    * standard ``nn.Module`` forward hooks work on ``model.backbone``

All inputs are shaped ``(B, C, T)`` (channels first), matching the WHAR Arena /
whar-models convention used by the reference implementations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BaseHARModel(nn.Module):
    """Common base: subclass sets ``self.backbone`` and ``self.classifier``."""

    name = "base"

    def __init__(self, in_ch: int, n_classes: int, T: int | None = None):
        super().__init__()
        self.in_ch = int(in_ch)
        self.n_classes = int(n_classes)
        self.T = int(T) if T is not None else None
        # sub-modules (assigned by subclasses)
        self.backbone: nn.Module | None = None
        self.classifier: nn.Module | None = None
        # pluggable modules applied to the feature between backbone and head
        self.plugins = nn.ModuleList()

    # ------------------------------------------------------------------ API
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """Return the intermediate representation (B, D)."""
        feats = self.backbone(x)
        for p in self.plugins:
            feats = p(feats)
        return feats

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        """Map the intermediate representation to logits (B, K)."""
        return self.classifier(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,C,T) -> (B,K)
        return self.head(self.extract(x))

    # ------------------------------------------------------ pluggable modules
    def insert_plugin(self, module: nn.Module, index: int | None = None) -> "BaseHARModel":
        """Insert a custom module applied to the feature vector before the head."""
        if index is None:
            self.plugins.append(module)
        else:
            self.plugins.insert(index, module)
        return self

    def clear_plugins(self) -> "BaseHARModel":
        self.plugins = nn.ModuleList()
        return self

    # ---------------------------------------------------- freeze / unfreeze
    @staticmethod
    def _set_requires_grad(module: nn.Module, flag: bool) -> None:
        for p in module.parameters():
            p.requires_grad = flag

    def freeze_backbone(self):
        self._set_requires_grad(self.backbone, False)
        return self

    def unfreeze_backbone(self):
        self._set_requires_grad(self.backbone, True)
        return self

    def freeze_head(self):
        self._set_requires_grad(self.classifier, False)
        return self

    def unfreeze_head(self):
        self._set_requires_grad(self.classifier, True)
        return self

    def freeze_all(self):
        self.requires_grad_(False)
        return self

    def unfreeze_all(self):
        self.requires_grad_(True)
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def n_params(self, trainable_only: bool = False) -> int:
        ps = self.trainable_parameters() if trainable_only else list(self.parameters())
        return int(sum(p.numel() for p in ps))

    # ------------------------------------------------------------ utilities
    @torch.no_grad()
    def feature_dim(self, T: int | None = None) -> int:
        """Feature dimensionality D produced by ``extract`` on a dummy batch."""
        was_training = self.training
        self.eval()
        length = T or self.T or 128
        x = torch.zeros(2, self.in_ch, length, device=self._device())
        d = int(self.extract(x).shape[-1])
        self.train(was_training)
        return d

    @torch.no_grad()
    def macs(self, T: int | None = None) -> int:
        """Multiply-accumulate count for one forward pass (thop if available)."""
        length = T or self.T or 128
        x = torch.zeros(1, self.in_ch, length, device=self._device())
        try:
            from thop import profile  # type: ignore

            macs, _ = profile(self, inputs=(x,), verbose=False)
            return int(macs)
        except Exception:
            return -1

    def _device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        return torch.device("cpu")
