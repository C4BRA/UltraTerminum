"""Continuum-4 (C4): Four-Pillar Brain-Like Architecture Research Suite."""

from continuum4.config import BaselineConfig, C4Config, baseline_micro, c4_micro, c4_nano, c4_reasoning, c4_tiny
from continuum4.diagnostics import count_parameters, evaluate_test_a_verdict
from continuum4.model import BaselineMoEModel, C4Output, Continuum4Model

__all__ = [
    "BaselineConfig",
    "BaselineMoEModel",
    "C4Config",
    "C4Output",
    "Continuum4Model",
    "baseline_micro",
    "c4_micro",
    "c4_nano",
    "c4_reasoning",
    "c4_tiny",
    "count_parameters",
    "evaluate_test_a_verdict",
]
