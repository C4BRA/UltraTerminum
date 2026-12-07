"""Native JAX / Flax NNX implementation of Continuum-4 (`C4v4`) for Google TPUs (v6e / v5e)."""

from continuum4_jax.config import (
    BaselineJaxConfig,
    C4JaxConfig,
    baseline_jax_micro,
    baseline_jax_v6e_micro,
    c4_jax_micro_v4,
    c4_jax_reasoning,
    c4_jax_tiny,
    c4_jax_v6e_micro,
)
from continuum4_jax.mhc import BufferState
from continuum4_jax.model import (
    BaselineMoEJaxModel,
    Continuum4JaxModel,
    count_parameters_jax,
    evaluate_test_a_verdict,
)

__all__ = [
    "BaselineJaxConfig",
    "BaselineMoEJaxModel",
    "BufferState",
    "C4JaxConfig",
    "Continuum4JaxModel",
    "baseline_jax_micro",
    "baseline_jax_v6e_micro",
    "c4_jax_micro_v4",
    "c4_jax_reasoning",
    "c4_jax_tiny",
    "c4_jax_v6e_micro",
    "count_parameters_jax",
    "evaluate_test_a_verdict",
]
