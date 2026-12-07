"""Pillar 4: Sparse Conditional Routing in Native JAX / Flax NNX (`jax.lax.ragged_dot`).

Implements:
    - `SwiGLUExpert`: Standard gated SwiGLU FFN.
    - `AuxLossFreeMoE`: Stacked 3D routed expert weights `(E, D, 2H)` & `(E, H, D)` dispatched
      via `jax.lax.ragged_dot` (ZERO padding, ZERO token dropping, ZERO host sync on TPU!),
      with pure dense fallback (`use_ragged_dot=False`) and functional primal-dual bias updates.
    - `CausalBucketedDepthRouter`: Strictly causal primal-dual depth gate returning pure tensors
      so `@jax.jit` + `jax.value_and_grad` + `jax.lax.scan` stay 100% side-effect free.
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from continuum4_jax.mhc import BufferState, linear_proj

_ModuleList = getattr(nnx, "List", list)
_HAS_RAGGED_DOT = hasattr(jax.lax, "ragged_dot")


def _kaiming_uniform(key: jax.Array, shape: Tuple[int, ...], fan_in: int) -> jax.Array:
    bound = 1.0 / math.sqrt(max(fan_in, 1))
    return jax.random.uniform(key, shape, dtype=jnp.float32, minval=-bound, maxval=bound)


class SwiGLUExpert(nnx.Module):
    """Compact SwiGLU feed-forward expert."""

    def __init__(self, d_model: int, d_hidden: int, *, rngs: nnx.Rngs) -> None:
        k1, k2 = jax.random.split(rngs.params(), 2)
        self.w_gate_up = nnx.Param(_kaiming_uniform(k1, (d_model, 2 * d_hidden), d_model))
        self.w_down = nnx.Param(_kaiming_uniform(k2, (d_hidden, d_model), d_hidden))

    def __call__(self, x: jax.Array, compute_dtype=None) -> jax.Array:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        gu = linear_proj(x, self.w_gate_up[...], compute_dtype=dt)
        gate, up = jnp.split(gu, 2, axis=-1)
        return linear_proj(jax.nn.silu(gate) * up, self.w_down[...], compute_dtype=dt)


class AuxLossFreeMoE(nnx.Module):
    """Shared + Routed Sparse MoE with DeepSeek Auxiliary-Loss-Free Primal-Dual Balancing.

    Uses `jax.lax.ragged_dot` for unpadded exact top-k dispatch on TPU v4/v5e/v6e and CPU.
    Returns `(output, load_counts (E,), load_total ())` purely so primal-dual bias updates
    run cleanly outside autograd inside `@jax.jit` / `jax.lax.scan`.
    """

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_routed_experts: int = 8,
        n_shared_experts: int = 1,
        top_k: int = 2,
        bias_lr: float = 0.005,
        use_ragged_dot: bool = True,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.d_expert = d_expert
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.top_k = min(top_k, n_routed_experts)
        self.bias_lr = bias_lr
        self.use_ragged_dot = bool(use_ragged_dot and _HAS_RAGGED_DOT)

        k1, k2, k3 = jax.random.split(rngs.params(), 3)
        self.router_w = nnx.Param(_kaiming_uniform(k1, (d_model, n_routed_experts), d_model))
        self.shared_experts = _ModuleList(
            [SwiGLUExpert(d_model, d_expert, rngs=rngs) for _ in range(n_shared_experts)]
        )
        self.routed_w_gate_up = nnx.Param(_kaiming_uniform(k2, (n_routed_experts, d_model, 2 * d_expert), d_model))
        self.routed_w_down = nnx.Param(_kaiming_uniform(k3, (n_routed_experts, d_expert, d_model), d_expert))

        self.expert_bias = BufferState(jnp.zeros((n_routed_experts,), dtype=jnp.float32))
        self.last_load_frac = BufferState(jnp.full((n_routed_experts,), 1.0 / n_routed_experts, dtype=jnp.float32))

    def routed_param_count(self) -> int:
        return int(self.routed_w_gate_up[...].size + self.routed_w_down[...].size)

    def _dispatch_ragged_dot(
        self,
        x_flat: jax.Array,
        topk_idx: jax.Array,
        topk_weights: jax.Array,
        dt,
    ) -> jax.Array:
        """Exact top-k dispatch in 2 `jax.lax.ragged_dot` calls with ZERO padding & ZERO sync."""
        n_tok, d = x_flat.shape
        k = self.top_k
        e = self.n_routed_experts

        flat_exp = topk_idx.reshape(-1)  # (N*K,)
        flat_w = topk_weights.reshape(-1, 1)  # (N*K, 1)
        order = jnp.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[order]
        orig_tok_idx = order // k

        group_sizes = jnp.bincount(sorted_exp, length=e).astype(jnp.int32)
        sorted_x = x_flat[orig_tok_idx].astype(dt)
        w_gu = self.routed_w_gate_up[...].astype(dt)
        w_dn = self.routed_w_down[...].astype(dt)

        gu = jax.lax.ragged_dot(sorted_x, w_gu, group_sizes, preferred_element_type=jnp.float32).astype(dt)
        gate, up = jnp.split(gu, 2, axis=-1)
        hid = jax.nn.silu(gate) * up
        exp_out = jax.lax.ragged_dot(hid, w_dn, group_sizes, preferred_element_type=jnp.float32).astype(dt)

        weighted = (exp_out.astype(jnp.float32) * flat_w[order].astype(jnp.float32)).astype(dt)
        out = jnp.zeros((n_tok, d), dtype=dt).at[orig_tok_idx].add(weighted)
        return out

    def _dispatch_dense(
        self,
        x_flat: jax.Array,
        topk_idx: jax.Array,
        topk_weights: jax.Array,
        dt,
    ) -> jax.Array:
        """Exact zero-sync fallback via static batched einsums (for parity / older JAX)."""
        n_tok = x_flat.shape[0]
        e = self.n_routed_experts
        w_sparse = jnp.zeros((n_tok, e), dtype=jnp.float32)
        row_i = jnp.arange(n_tok)[:, None]
        w_sparse = w_sparse.at[row_i, topk_idx].set(topk_weights.astype(jnp.float32))

        xf = x_flat.astype(dt)
        w_gu = self.routed_w_gate_up[...].astype(dt)
        w_dn = self.routed_w_down[...].astype(dt)

        def _exp_body(acc, inp):
            w_gu_e, w_dn_e, w_col = inp
            gu = jax.lax.dot_general(xf, w_gu_e, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32).astype(dt)
            g, u = jnp.split(gu, 2, axis=-1)
            eo = jax.lax.dot_general(jax.nn.silu(g) * u, w_dn_e, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            return acc + eo * w_col[:, None], None

        out_f, _ = jax.lax.scan(_exp_body, jnp.zeros((n_tok, self.d_model), dtype=jnp.float32), (w_gu, w_dn, w_sparse.T))
        return out_f.astype(dt)

    def __call__(
        self,
        x: jax.Array,
        active_mask: Optional[jax.Array] = None,
        compute_dtype=None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)
        active_flat = active_mask.astype(jnp.bool_).reshape(-1) if active_mask is not None else None

        # 1. Shared experts (no extra zero-tensor allocation when shared >= 1)
        shared_out: Optional[jax.Array] = None
        for exp in self.shared_experts:
            eo = exp(x_flat, compute_dtype=dt)
            shared_out = eo if shared_out is None else (shared_out + eo)

        # 2. Aux-loss-free biased selection, clean unbiased combination weights
        raw_logits = linear_proj(x_flat, self.router_w[...], compute_dtype=dt).astype(jnp.float32)
        raw_scores = jax.nn.sigmoid(raw_logits)
        biased_scores = raw_scores + self.expert_bias[...][None, :]
        _, topk_idx = jax.lax.top_k(biased_scores, k=self.top_k)  # (N, K)

        topk_raw = jnp.take_along_axis(raw_scores, topk_idx, axis=-1)
        topk_weights = (topk_raw / jnp.maximum(jnp.sum(topk_raw, axis=-1, keepdims=True), 1e-8)).astype(dt)
        if active_flat is not None:
            topk_weights = topk_weights * active_flat.astype(dt)[:, None]

        # Pure functional load accumulation
        flat_idx = jax.lax.stop_gradient(topk_idx).reshape(-1)
        if active_flat is not None:
            src = jnp.broadcast_to(active_flat.astype(jnp.float32)[:, None], topk_idx.shape).reshape(-1)
            counts = jnp.bincount(flat_idx, weights=src, length=self.n_routed_experts).astype(jnp.float32)
            total = jnp.sum(src)
        else:
            counts = jnp.bincount(flat_idx, length=self.n_routed_experts).astype(jnp.float32)
            total = jnp.asarray(float(flat_idx.size), dtype=jnp.float32)

        # 3. Dispatch
        if self.use_ragged_dot:
            routed_out = self._dispatch_ragged_dot(x_flat, topk_idx, topk_weights, dt)
        else:
            routed_out = self._dispatch_dense(x_flat, topk_idx, topk_weights, dt)

        combined = routed_out if shared_out is None else (shared_out + routed_out)
        if active_flat is not None:
            combined = combined * active_flat.astype(dt)[:, None]
        return combined.reshape(orig_shape), counts, total

    def apply_primal_dual(self, counts: jax.Array, total: jax.Array) -> None:
        """Update `expert_bias` and `last_load_frac` in-place (called inside pure post-step merge)."""
        has_data = total > 0.0
        load_frac = counts / jnp.maximum(total, 1.0)
        target = 1.0 / float(self.n_routed_experts)
        delta = self.bias_lr * jnp.sign(target - load_frac) * has_data.astype(jnp.float32)
        new_bias = self.expert_bias[...] + delta
        self.expert_bias[...] = new_bias - jnp.mean(new_bias)
        self.last_load_frac[...] = jnp.where(has_data, load_frac, self.last_load_frac[...])

    def load_metrics_jax(self) -> Tuple[jax.Array, jax.Array]:
        lf = self.last_load_frac[...]
        cv = jnp.std(lf) / jnp.maximum(jnp.mean(lf), 1e-8)
        dead = jnp.sum((lf < (0.05 / float(self.n_routed_experts))).astype(jnp.float32))
        return cv, dead


class CausalBucketedDepthRouter(nnx.Module):
    """Strictly causal primal-dual depth gate matching PyTorch `CausalBucketedDepthRouter`."""

    def __init__(
        self,
        d_model: int,
        max_loops: int = 4,
        target_fracs: Tuple[float, ...] = (1.0, 0.50, 0.25, 0.125),
        mode: Literal["predictive_gap", "learned_mor", "uniform", "random"] = "predictive_gap",
        delta_weight: float = 0.25,
        bias_lr: float = 0.02,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.max_loops = max_loops
        self.mode = mode
        self.delta_weight = delta_weight
        self.bias_lr = bias_lr

        fracs = list(target_fracs[:max_loops])
        while len(fracs) < max_loops:
            fracs.append(fracs[-1] * 0.5)
        self._target_fracs_tuple = tuple(float(f) for f in fracs)

        init_thresh = [0.0] + [0.65 + 0.25 * (k - 1) for k in range(1, max_loops)]
        self.thresholds = BufferState(jnp.asarray(init_thresh, dtype=jnp.float32))
        self.last_active_fracs = BufferState(jnp.asarray(fracs, dtype=jnp.float32))

        if mode == "learned_mor":
            k1 = rngs.params()
            self.mor_w = nnx.Param(_kaiming_uniform(k1, (d_model, 1), d_model))
            self.mor_b = nnx.Param(jnp.zeros((1,), dtype=jnp.float32))
        else:
            self.mor_w = None
            self.mor_b = None

    def compute_priority(
        self,
        surprise: jax.Array,
        state_delta_norm: jax.Array,
        lane_summary: jax.Array,
        rng_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        if self.mode == "predictive_gap":
            return jax.lax.stop_gradient(surprise) + self.delta_weight * jax.lax.stop_gradient(state_delta_norm)
        if self.mode == "learned_mor":
            assert self.mor_w is not None and self.mor_b is not None
            return linear_proj(lane_summary, self.mor_w[...], self.mor_b[...], compute_dtype=jnp.float32).squeeze(-1)
        if self.mode == "random":
            key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
            return jax.random.uniform(key, surprise.shape, dtype=jnp.float32)
        return jnp.ones_like(surprise, dtype=jnp.float32)

    def select_active_mask(
        self,
        loop_idx: int,
        priority: jax.Array,
        prev_active_mask: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return `(active_mask (B, M) bool, active_sum (), valid_sum ())`."""
        b, m = priority.shape
        if loop_idx == 0 or self.mode == "uniform":
            ones = jnp.ones((b, m), dtype=jnp.bool_)
            tot = jnp.asarray(float(b * m), dtype=jnp.float32)
            return ones, tot, tot

        prev = prev_active_mask.astype(jnp.bool_)
        if self.mode == "random":
            target = self._target_fracs_tuple[loop_idx]
            prev_target = max(self._target_fracs_tuple[loop_idx - 1], 1e-6)
            cond_p = min(max(target / prev_target, 0.0), 1.0)
            active = prev & (priority >= (1.0 - cond_p))
            return active, jnp.sum(active.astype(jnp.float32)), jnp.asarray(float(b * m), dtype=jnp.float32)

        thresh = self.thresholds[...][loop_idx]
        active = prev & (priority >= thresh)
        return active, jnp.sum(active.astype(jnp.float32)), jnp.asarray(float(b * m), dtype=jnp.float32)

    def apply_primal_dual(self, active_sums: jax.Array, valid_sums: jax.Array) -> None:
        """Exact match to PyTorch `update_thresholds`: linear `bias_lr * (actual - target)`."""
        target = jnp.asarray(self._target_fracs_tuple, dtype=jnp.float32)
        has_data = valid_sums > 0.0
        actual = active_sums / jnp.maximum(valid_sums, 1.0)
        step = self.bias_lr * (actual - target) * has_data.astype(jnp.float32)
        step = step.at[0].set(0.0)
        self.thresholds[...] = self.thresholds[...] + step
        self.last_active_fracs[...] = jnp.where(has_data, actual, self.last_active_fracs[...])

    def depth_metrics_dict(self) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        laf = self.last_active_fracs[...]
        th = self.thresholds[...]
        for k in range(1, self.max_loops):
            stats[f"loop{k}_active_frac"] = float(laf[k])
            stats[f"loop{k}_thresh"] = float(th[k])
        return stats
