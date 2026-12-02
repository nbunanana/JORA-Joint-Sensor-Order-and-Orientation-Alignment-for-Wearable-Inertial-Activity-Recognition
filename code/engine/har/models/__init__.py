"""Unified model registry / builder.

    model = build_base('tinyhar', in_ch, n_classes, T=T)
    feats = model.extract(x); logits = model.head(feats)
"""
from __future__ import annotations

from .base import BaseHARModel
from .tinyhar import TinyHAR
from .tinierhar import TinierHAR
from .deepconvlstm import DeepConvLSTM
from .cnn_har import CNNHAR
from .erm import ERM
from .classical import RandomForestHAR

NEURAL_MODELS = {
    "tinyhar": TinyHAR,
    "tinierhar": TinierHAR,
    "deepconvlstm": DeepConvLSTM,
    "cnn_har": CNNHAR,
    "erm": ERM,
}
MODEL_NAMES = list(NEURAL_MODELS) + ["random_forest"]

# published (WHAR Arena) parameter counts, for reference in reports
PUBLISHED_PARAMS = {
    "cnn_har": 63_200,
    "tinyhar": 159_100,
    "tinierhar": 7_300,
    "deepconvlstm": 457_900,
}


def build_base(name: str, in_ch: int, n_classes: int, T: int | None = None, **kwargs):
    """Build a model by name. Neural models implement the extract/head contract."""
    if name in NEURAL_MODELS:
        return NEURAL_MODELS[name](in_ch, n_classes, T, **kwargs)
    if name == "random_forest":
        return RandomForestHAR(**kwargs)
    raise KeyError(f"unknown model '{name}' (available: {MODEL_NAMES})")


__all__ = ["build_base", "BaseHARModel", "NEURAL_MODELS", "MODEL_NAMES",
           "PUBLISHED_PARAMS", "TinyHAR", "TinierHAR", "DeepConvLSTM", "CNNHAR",
           "ERM", "RandomForestHAR"]
