"""Epps-Pulley SIGReg + Weak-SIGReg Covariance Regularizer & Collapse Diagnostics (JAX).

Mathematically identical to `src/continuum4/sigreg.py` with explicit PRNG keys for strict
JIT determinism and `max_ep_samples` subsampling to keep unchunked HBM bounded on TPU.
"""

from __future__ import annotations

from typing import Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np


class SIGRegLoss:
    """Stateless Epps-Pulley + Weak-SIGReg loss (pure float32, XLA-fused)."""

    def __init__(
        self,
        num_slices: int = 256,
        num_knots: int = 32,
        t_min: float = 0.2,
        t_max: float = 4.0,
        cov_weight: float = 0.25,
        var_weight: float = 1.0,
        max_ep_samples: int = 4096,
    ) -> None:
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.cov_weight = cov_weight
        self.var_weight = var_weight
        self.max_ep_samples = max_ep_samples

        t_nodes = np.linspace(t_min, t_max, num_knots, dtype=np.float32)
        dt = (t_max - t_min) / max(num_knots - 1, 1)
        weights = np.full((num_knots,), 2.0 * dt, dtype=np.float32)
        weights[0] = dt
        weights[-1] = dt
        target_cf = np.exp(-0.5 * (t_nodes ** 2)).astype(np.float32)

        self._t_nodes = t_nodes
        self._quad_weights = weights
        self._target_cf = target_cf

    def __call__(
        self,
        z: jax.Array,
        key: jax.Array,
        u_override: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Compute scalar FP32 SIGReg + Weak-SIGReg penalty on static-shape embeddings (..., D)."""
        z_flat = z.astype(jnp.float32).reshape(-1, z.shape[-1])
        n_samples, dim = z_flat.shape
        if n_samples < 4:
            return jnp.zeros((), dtype=jnp.float32)

        k_u, k_ep = jax.random.split(key)
        if u_override is not None:
            u = u_override.astype(jnp.float32)
        else:
            u = jax.random.normal(k_u, (self.num_slices, dim), dtype=jnp.float32)
            u = u / jnp.maximum(jnp.linalg.norm(u, axis=-1, keepdims=True), 1e-8)

        if self.max_ep_samples > 0 and n_samples > self.max_ep_samples:
            ep_idx = jax.random.randint(k_ep, (self.max_ep_samples,), 0, n_samples)
            z_ep = z_flat[ep_idx]
        else:
            z_ep = z_flat

        # 1D projections: (M, N_ep) with FP32 accumulator
        proj = jax.lax.dot_general(
            u, z_ep, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        t_nodes = jnp.asarray(self._t_nodes, dtype=jnp.float32)[None, None, :]
        target_cf = jnp.asarray(self._target_cf, dtype=jnp.float32)[None, :]
        quad_w = jnp.asarray(self._quad_weights, dtype=jnp.float32)[None, :]

        angles = proj[:, :, None] * t_nodes  # (M, N_ep, K)
        ecf_real = jnp.mean(jnp.cos(angles), axis=1)
        ecf_imag = jnp.mean(jnp.sin(angles), axis=1)

        diff_real = ecf_real - target_cf
        integrand = jnp.square(diff_real) + jnp.square(ecf_imag)
        ep_loss = jnp.mean(jnp.sum(integrand * quad_w, axis=-1))

        extra = jnp.zeros((), dtype=jnp.float32)
        if (self.cov_weight > 0.0 or self.var_weight > 0.0) and n_samples > 8:
            mean = jnp.mean(z_flat, axis=0, keepdims=True)
            centered = z_flat - mean
            if self.var_weight > 0.0:
                std = jnp.sqrt(jnp.mean(jnp.square(centered), axis=0) + 1e-4)
                var_loss = jnp.mean(jnp.square(std - 1.0)) + jnp.mean(jnp.square(mean.squeeze(0)))
                extra = extra + self.var_weight * var_loss
            if self.cov_weight > 0.0:
                cov = jax.lax.dot_general(
                    centered, centered, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ) / float(n_samples - 1)
                diag = jnp.diag(jnp.diag(cov))
                off_diag = cov - diag
                cov_loss = jnp.sum(jnp.square(off_diag)) / float(dim)
                extra = extra + self.cov_weight * cov_loss

        return ep_loss + extra


def compute_collapse_diagnostics_np(z: np.ndarray, seed: int = 0) -> Dict[str, float]:
    """Compute FP32 effective rank, variance, norm ratio, and off-diagonal cov RMS on CPU host."""
    z_flat = np.asarray(z, dtype=np.float32).reshape(-1, z.shape[-1])
    n, d = z_flat.shape
    if n < 4:
        return {
            "effective_rank": 0.0,
            "effective_rank_ratio": 0.0,
            "mean_var": 0.0,
            "mean_norm_ratio": 0.0,
            "off_diag_cov_rms": 0.0,
        }
    if n > 2048:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=2048, replace=False)
        z_flat = z_flat[idx]
        n = 2048

    centered = z_flat - z_flat.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(max(n - 1, 1))
    diag = np.diag(cov)
    mean_var = float(diag.mean())
    off_diag = cov - np.diag(diag)
    off_diag_rms = float(np.sqrt(np.mean(off_diag ** 2)))

    eigvals = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
    probs = eigvals / eigvals.sum()
    entropy = -float(np.sum(probs * np.log(probs)))
    eff_rank = float(np.exp(entropy))
    eff_rank_ratio = eff_rank / float(d)
    mean_norm_ratio = float(np.mean(np.linalg.norm(z_flat, axis=-1)) / np.sqrt(d))

    return {
        "effective_rank": eff_rank,
        "effective_rank_ratio": eff_rank_ratio,
        "mean_var": mean_var,
        "mean_norm_ratio": mean_norm_ratio,
        "off_diag_cov_rms": off_diag_rms,
    }
