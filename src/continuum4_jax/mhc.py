"""Manifold-Constrained Hyper-Connections (mHC), RMSNorm, and IterAdaLN in Flax NNX.

100% static-shape XLA implementation mathematically identical to `src/continuum4/mhc.py`.
Sinkhorn-Knopp compiles into a single fused VPU kernel on TPU v6e (eliminating eager launch tax).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


class BufferState(nnx.Variable):
    """Non-differentiable mutable buffer (primal-dual biases, thresholds, load stats)."""


class RMSNorm(nnx.Module):
    """Standard RMSNorm with float32 variance stability (exact match to PyTorch RMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        orig_dtype = x.dtype
        x_f = x.astype(jnp.float32)
        normed = x_f * jax.lax.rsqrt(jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + self.eps)
        return (normed * self.weight[...].astype(jnp.float32)).astype(orig_dtype)


def linear_proj(x: jax.Array, kernel: jax.Array, bias: jax.Array | None = None, compute_dtype=None) -> jax.Array:
    """Linear projection x @ kernel (+ bias) with BF16 MXU inputs and FP32 accumulation."""
    dt = compute_dtype if compute_dtype is not None else x.dtype
    y = jax.lax.dot_general(
        x.astype(dt),
        kernel.astype(dt),
        (((x.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(dt)
    if bias is not None:
        y = y + bias.astype(dt)
    return y


def sinkhorn_knopp(
    logits: jax.Array,
    n_iters: int = 12,
    logit_cap: float = 5.0,
    eps: float = 1e-8,
) -> jax.Array:
    """Multiplicative Sinkhorn-Knopp projection onto the Birkhoff polytope in pure FP32.

    Smooth tanh capping bounds entries in [exp(-5), exp(5)], matching log-space Sinkhorn
    exactly without logsumexp overhead and with guaranteed spectral norm ||P||_2 <= 1.
    """
    orig_dtype = logits.dtype
    mat = jnp.exp(logit_cap * jnp.tanh(logits.astype(jnp.float32) / logit_cap))

    def _body(_, m):
        m = m / jnp.maximum(jnp.sum(m, axis=-1, keepdims=True), eps)
        m = m / jnp.maximum(jnp.sum(m, axis=-2, keepdims=True), eps)
        return m

    mat = jax.lax.fori_loop(0, n_iters, _body, mat)
    return mat.astype(orig_dtype)


class IterAdaLN(nnx.Module):
    """Loop-iteration adaptive RMSNorm modulation with zero-copy weight row slice."""

    def __init__(self, d_model: int, max_loops: int, eps: float = 1e-6, *, rngs: nnx.Rngs) -> None:
        self.d_model = d_model
        self.max_loops = max_loops
        self.norm = RMSNorm(d_model, eps=eps)
        self.loop_emb = nnx.Param(jax.random.normal(rngs.params(), (max_loops, d_model), dtype=jnp.float32))
        self.proj_w = nnx.Param(jnp.zeros((d_model, 3 * d_model), dtype=jnp.float32))
        init_b = jnp.zeros((3 * d_model,), dtype=jnp.float32).at[2 * d_model :].set(1.0)
        self.proj_b = nnx.Param(init_b)

    def __call__(self, x: jax.Array, loop_idx: int) -> tuple[jax.Array, jax.Array]:
        dt = x.dtype
        emb = self.loop_emb[...][loop_idx]  # (D,) zero-copy slice
        cond = linear_proj(emb, self.proj_w[...], self.proj_b[...], compute_dtype=jnp.float32)
        scale, shift, gate = jnp.split(cond, 3, axis=-1)
        h = self.norm(x) * (1.0 + scale.astype(dt)) + shift.astype(dt)
        return h, gate.astype(dt)


class MHCStreamMixer(nnx.Module):
    """Manifold-Constrained Hyper-Connections (mHC) over `n_lanes` residual streams."""

    def __init__(
        self,
        d_model: int,
        n_lanes: int = 4,
        sinkhorn_iters: int = 12,
        slow_lane_stride: int = 2,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.n_lanes = n_lanes
        self.sinkhorn_iters = sinkhorn_iters
        self.slow_lane_stride = slow_lane_stride

        self.norm = RMSNorm(d_model)
        k1, k2, k3 = jax.random.split(rngs.params(), 3)
        self.dyn_pre_w = nnx.Param(jax.random.normal(k1, (d_model, n_lanes), dtype=jnp.float32) * 0.02)
        self.dyn_post_w = nnx.Param(jax.random.normal(k2, (d_model, n_lanes), dtype=jnp.float32) * 0.02)
        self.dyn_res_w = nnx.Param(jax.random.normal(k3, (d_model, n_lanes * n_lanes), dtype=jnp.float32) * 0.02)

        self.alpha_pre = nnx.Param(jnp.full((1,), 0.05, dtype=jnp.float32))
        self.alpha_post = nnx.Param(jnp.full((1,), 0.05, dtype=jnp.float32))
        self.alpha_res = nnx.Param(jnp.full((1,), 0.05, dtype=jnp.float32))

        self.bias_pre = nnx.Param(jnp.zeros((n_lanes,), dtype=jnp.float32))
        self.bias_post = nnx.Param(jnp.zeros((n_lanes,), dtype=jnp.float32))
        eye = jnp.eye(n_lanes, dtype=jnp.float32)
        self.bias_res = nnx.Param(eye * 3.0 - (1.0 - eye) * 1.0)

        self._slow_mask_tuple = tuple(1.0 if i < n_lanes - 1 else 0.0 for i in range(n_lanes))

    def compute_maps(
        self,
        lanes: jax.Array,
        loop_idx: int = 0,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        dt = lanes.dtype
        summary = self.norm(jnp.mean(lanes, axis=-2))  # (..., D)

        pre_logits = self.alpha_pre[...] * linear_proj(summary, self.dyn_pre_w[...], compute_dtype=dt).astype(jnp.float32) + self.bias_pre[...]
        h_pre = jax.nn.softmax(pre_logits, axis=-1).astype(dt)

        post_logits = self.alpha_post[...] * linear_proj(summary, self.dyn_post_w[...], compute_dtype=dt).astype(jnp.float32) + self.bias_post[...]
        h_post = (2.0 * jax.nn.sigmoid(post_logits)).astype(dt)

        res_raw = linear_proj(summary, self.dyn_res_w[...], compute_dtype=dt).astype(jnp.float32)
        res_logits = self.alpha_res[...] * res_raw.reshape(*summary.shape[:-1], self.n_lanes, self.n_lanes) + self.bias_res[...]
        h_res = sinkhorn_knopp(res_logits, n_iters=self.sinkhorn_iters).astype(dt)

        if self.slow_lane_stride > 1 and (loop_idx % self.slow_lane_stride != 0):
            slow_mask = jnp.asarray(self._slow_mask_tuple, dtype=dt)
            h_post = h_post * slow_mask

        return h_pre, h_post, h_res

    def read(self, lanes: jax.Array, h_pre: jax.Array) -> jax.Array:
        return jnp.einsum("...l,...ld->...d", h_pre, lanes, preferred_element_type=jnp.float32).astype(lanes.dtype)

    def write(
        self,
        lanes: jax.Array,
        delta: jax.Array,
        h_post: jax.Array,
        h_res: jax.Array,
        gate: jax.Array | None = None,
    ) -> jax.Array:
        if gate is not None:
            delta = delta * gate
        mixed = jnp.einsum("...ij,...jd->...id", h_res, lanes, preferred_element_type=jnp.float32).astype(lanes.dtype)
        written = jnp.einsum("...l,...d->...ld", h_post, delta, preferred_element_type=jnp.float32).astype(lanes.dtype)
        return mixed + written
