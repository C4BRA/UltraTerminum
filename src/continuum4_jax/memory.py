"""Pillar 1 Memory Substrates in Native JAX / Flax NNX (Stage 1: KDA + Stage 2: uLaCET-MoE).

Implements:
    1. `kda_chunkwise` + `KDALinearAttention`: Exact batched midpoint-factored 4D WY solver
       using `jax.lax.linalg.triangular_solve` and `jax.lax.scan` over chunks (pure FP32
       accumulation for decay/solve stability, zero XLA unroll bloat at long context!).
    2. `newton_schulz_5` + `ULaCETMemoryPool` + `ULaCETState`: Globally shared elastic fast-weight
       SwiGLU pool updated at concept chunk boundaries via 5-step quintic Newton-Schulz
       orthogonalization with diagonal Fisher anchor (supports FullTarget, DeepWrite, and GAP).

100% static-shape, mathematically identical to `src/continuum4/memory.py`.
"""

from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from continuum4_jax.mhc import BufferState, RMSNorm, linear_proj


# ===========================================================================
# 1. Kimi Delta Attention (KDA): Batched WY Solver with `jax.lax.scan`
# ===========================================================================

def kda_recurrent_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    log_alpha: jax.Array,
    beta: jax.Array,
    init_state: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Exact step-by-step reference implementation of channel-wise Gated DeltaNet (KDA)."""
    orig_dtype = q.dtype
    b, h, _, dk = q.shape
    dv = v.shape[-1]
    s0 = (
        init_state.astype(jnp.float32)
        if init_state is not None
        else jnp.zeros((b, h, dk, dv), dtype=jnp.float32)
    )
    xs = (
        jnp.moveaxis(q.astype(jnp.float32), 2, 0),
        jnp.moveaxis(k.astype(jnp.float32), 2, 0),
        jnp.moveaxis(v.astype(jnp.float32), 2, 0),
        jnp.moveaxis(jnp.exp(log_alpha.astype(jnp.float32)), 2, 0),
        jnp.moveaxis(beta.astype(jnp.float32), 2, 0),
    )

    def _step(S, inp):
        q_t, k_t, v_t, a_t, b_t = inp
        S = a_t[..., None] * S
        v_hat = jnp.einsum("bhkd,bhk->bhd", S, k_t)
        u_t = b_t[..., None] * (v_t - v_hat)
        S = S + jnp.einsum("bhk,bhd->bhkd", k_t, u_t)
        o_t = jnp.einsum("bhkd,bhk->bhd", S, q_t)
        return S, o_t

    S_end, outs = jax.lax.scan(_step, s0, xs)
    outs = jnp.moveaxis(outs, 0, 2)
    return outs.astype(orig_dtype), S_end.astype(orig_dtype)


def kda_chunkwise(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    log_alpha: jax.Array,
    beta: jax.Array,
    chunk_size: int = 32,
    init_state: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Batched midpoint-factored 4D WY chunkwise solver using `jax.lax.scan` (FP32 internal).

    Assumes chunk decay span <= 8.0 (guaranteed by `KDALinearAttention`'s `min_log_alpha`).
    Matches `src/continuum4/memory.py::kda_chunkwise` bit-for-bit in FP32.
    """
    orig_dtype = q.dtype
    b, h, t, dk = q.shape
    dv = v.shape[-1]

    pad = (chunk_size - (t % chunk_size)) % chunk_size
    if pad > 0:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
        log_alpha = jnp.pad(log_alpha, ((0, 0), (0, 0), (0, pad), (0, 0)), constant_values=0.0)
        beta = jnp.pad(beta, ((0, 0), (0, 0), (0, pad)), constant_values=0.0)

    t_pad = q.shape[2]
    n_chunks = t_pad // chunk_size

    qf = q.astype(jnp.float32).reshape(b, h, n_chunks, chunk_size, dk)
    kf = k.astype(jnp.float32).reshape(b, h, n_chunks, chunk_size, dk)
    vf = v.astype(jnp.float32).reshape(b, h, n_chunks, chunk_size, dv)
    laf = log_alpha.astype(jnp.float32).reshape(b, h, n_chunks, chunk_size, dk)
    bf = beta.astype(jnp.float32).reshape(b, h, n_chunks, chunk_size)

    g = jnp.cumsum(laf, axis=3)  # (B, H, N, C, Dk)

    tril_strict = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.bool_), k=-1)
    tril_incl = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.bool_), k=0)
    eye_c = jnp.eye(chunk_size, dtype=jnp.float32)

    # 1. Batched midpoint-factored 4D intra-chunk A & L_qk across ALL N chunks simultaneously
    g_mid = 0.5 * (g[:, :, :, :1, :] + g[:, :, :, -1:, :])
    pos_scale = jnp.exp(jnp.clip(g - g_mid, -6.0, 6.0))
    neg_scale = jnp.exp(jnp.clip(g_mid - g, -6.0, 6.0))
    k_pos = kf * pos_scale
    k_neg = kf * neg_scale
    q_pos = qf * pos_scale

    kk = jnp.matmul(k_pos, jnp.swapaxes(k_neg, -1, -2), preferred_element_type=jnp.float32)
    A = jnp.where(tril_strict, kk, 0.0) * bf[..., None]
    qk = jnp.matmul(q_pos, jnp.swapaxes(k_neg, -1, -2), preferred_element_type=jnp.float32)
    L_qk = jnp.where(tril_incl, qk, 0.0)

    # 2. Single batched unit-lower-triangular WY solve across (B, H, N, C, C)
    exp_g = jnp.exp(jnp.minimum(g, 0.0))
    k_hat = kf * exp_g
    q_hat = qf * exp_g

    bf_exp = bf[..., None]
    rhs_cat = jnp.concatenate([bf_exp * vf, bf_exp * k_hat], axis=-1)  # (B, H, N, C, Dv + Dk)
    sol = jax.lax.linalg.triangular_solve(
        eye_c + A, rhs_cat, left_side=True, lower=True, unit_diagonal=True
    )
    u_base = sol[..., :dv]
    w_mat = sol[..., dv:]

    g_last = g[:, :, :, -1:, :]
    k_end = kf * jnp.exp(jnp.minimum(g_last - g, 0.0))
    state_decay = jnp.exp(jnp.minimum(g_last[:, :, :, 0, :], 0.0))[..., None]  # (B, H, N, Dk, 1)

    # 3. Inter-chunk state carry via `jax.lax.scan` (zero unrolled graph bloat!)
    s0 = (
        init_state.astype(jnp.float32)
        if init_state is not None
        else jnp.zeros((b, h, dk, dv), dtype=jnp.float32)
    )
    scan_in = (
        jnp.moveaxis(u_base, 2, 0),
        jnp.moveaxis(w_mat, 2, 0),
        jnp.moveaxis(q_hat, 2, 0),
        jnp.moveaxis(k_end, 2, 0),
        jnp.moveaxis(state_decay, 2, 0),
    )

    def _chunk_step(S, inp):
        ub, wm, qh, ke, sd = inp
        uc = ub - jnp.matmul(wm, S, preferred_element_type=jnp.float32)
        inter = jnp.matmul(qh, S, preferred_element_type=jnp.float32)
        S_next = sd * S + jnp.matmul(jnp.swapaxes(ke, -1, -2), uc, preferred_element_type=jnp.float32)
        return S_next, (uc, inter)

    S_final, (u_seq, inter_seq) = jax.lax.scan(_chunk_step, s0, scan_in)
    U_all = jnp.moveaxis(u_seq, 0, 2)
    inter_out = jnp.moveaxis(inter_seq, 0, 2)
    intra_out = jnp.matmul(L_qk, U_all, preferred_element_type=jnp.float32)
    out = (inter_out + intra_out).reshape(b, h, t_pad, dv)[:, :, :t, :]
    return out.astype(orig_dtype), S_final.astype(orig_dtype)


def _kaiming_uniform(key: jax.Array, shape: Tuple[int, ...], fan_in: int) -> jax.Array:
    bound = 1.0 / math.sqrt(max(fan_in, 1))
    return jax.random.uniform(key, shape, dtype=jnp.float32, minval=-bound, maxval=bound)


class KDALinearAttention(nnx.Module):
    """Kimi Delta Attention (channel-wise Gated DeltaNet) matching PyTorch `KDALinearAttention`."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 32, *, rngs: nnx.Rngs) -> None:
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size
        gate_rank = max(self.d_head, d_model // 4)

        keys = jax.random.split(rngs.params(), 8)
        self.qkv_w = nnx.Param(_kaiming_uniform(keys[0], (d_model, 3 * d_model), d_model))
        self.alpha_w1 = nnx.Param(_kaiming_uniform(keys[1], (d_model, gate_rank), d_model))
        self.alpha_w2 = nnx.Param(_kaiming_uniform(keys[2], (gate_rank, d_model), gate_rank))
        self.alpha_b2 = nnx.Param(jnp.full((d_model,), 2.5, dtype=jnp.float32))

        self.beta_w = nnx.Param(_kaiming_uniform(keys[3], (d_model, n_heads), d_model))
        self.beta_b = nnx.Param(jnp.full((n_heads,), -1.0, dtype=jnp.float32))

        self.out_gate_w = nnx.Param(_kaiming_uniform(keys[4], (d_model, d_model), d_model))
        self.out_norm = RMSNorm(self.d_head)
        self.out_w = nnx.Param(_kaiming_uniform(keys[5], (d_model, d_model), d_model))

        # Causal depthwise Conv1d (kernel=4, groups=3*d_model); weight stored as (3*D, 1, 4)
        self.conv_w = nnx.Param(_kaiming_uniform(keys[6], (3 * d_model, 1, 4), 4))
        self.conv_b = nnx.Param(_kaiming_uniform(keys[7], (3 * d_model,), 4))

    def __call__(
        self,
        x: jax.Array,
        init_state: Optional[jax.Array] = None,
        compute_dtype=None,
    ) -> Tuple[jax.Array, jax.Array]:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        b, t, d = x.shape

        qkv = linear_proj(x, self.qkv_w[...], compute_dtype=dt)  # (B, T, 3D)
        # Strictly causal left-padded depthwise Conv1d: pad (3, 0) on time axis
        qkv_nct = jnp.swapaxes(qkv, 1, 2)  # (B, 3D, T)
        qkv_conv = jax.lax.conv_general_dilated(
            qkv_nct.astype(dt),
            self.conv_w[...].astype(dt),
            window_strides=(1,),
            padding=((3, 0),),
            dimension_numbers=("NCT", "OIT", "NCT"),
            feature_group_count=3 * d,
            preferred_element_type=jnp.float32,
        ).astype(dt)
        qkv = jax.nn.silu(jnp.swapaxes(qkv_conv, 1, 2) + self.conv_b[...].astype(dt))
        q, k, v = jnp.split(qkv, 3, axis=-1)

        q = jnp.swapaxes(q.reshape(b, t, self.n_heads, self.d_head), 1, 2)  # (B, H, T, Dh)
        k = jnp.swapaxes(k.reshape(b, t, self.n_heads, self.d_head), 1, 2)
        v = jnp.swapaxes(v.reshape(b, t, self.n_heads, self.d_head), 1, 2)

        q_f = q.astype(jnp.float32)
        k_f = k.astype(jnp.float32)
        # Smooth rsqrt(+1e-12) avoids JAX 0/0 NaN gradient if a vector is identically zero
        q = (q_f * jax.lax.rsqrt(jnp.sum(jnp.square(q_f), axis=-1, keepdims=True) + 1e-12)).astype(dt)
        k = (k_f * jax.lax.rsqrt(jnp.sum(jnp.square(k_f), axis=-1, keepdims=True) + 1e-12)).astype(dt)

        a_h = linear_proj(x, self.alpha_w1[...], compute_dtype=dt)
        a_out = linear_proj(a_h, self.alpha_w2[...], self.alpha_b2[...], compute_dtype=dt).astype(jnp.float32)
        min_log_alpha = -8.0 / max(float(self.chunk_size), 1.0)
        log_alpha = jnp.swapaxes(
            jnp.maximum(jax.nn.log_sigmoid(a_out), min_log_alpha).reshape(b, t, self.n_heads, self.d_head),
            1, 2,
        )
        beta = jnp.swapaxes(
            jax.nn.sigmoid(linear_proj(x, self.beta_w[...], self.beta_b[...], compute_dtype=dt).astype(jnp.float32)),
            1, 2,
        )

        o, final_state = kda_chunkwise(q, k, v, log_alpha, beta, chunk_size=self.chunk_size, init_state=init_state)
        o = self.out_norm(o)
        o = jnp.swapaxes(o, 1, 2).reshape(b, t, d)
        o = o * jax.nn.silu(linear_proj(x, self.out_gate_w[...], compute_dtype=dt))
        return linear_proj(o, self.out_w[...], compute_dtype=dt), final_state


# ===========================================================================
# 2. Stage 2: uLaCET-MoE Globally Shared Fast-Weight Memory Pool
# ===========================================================================

def newton_schulz_5(G: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """5-step quintic Newton-Schulz orthogonalization in pure FP32 (Muon / LaCT)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    X = G.astype(jnp.float32)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = jnp.swapaxes(X, -2, -1)

    # Smooth Frobenius norm avoids JAX 0/0 NaN backward when an empty MoE expert has G == 0!
    norm = jnp.sqrt(jnp.sum(jnp.square(X), axis=(-2, -1), keepdims=True) + (eps * eps))
    X = X / norm

    def _iter(_, x):
        A = jnp.matmul(x, jnp.swapaxes(x, -2, -1), preferred_element_type=jnp.float32)
        B = b * A + c * jnp.matmul(A, A, preferred_element_type=jnp.float32)
        return a * x + jnp.matmul(B, x, preferred_element_type=jnp.float32)

    X = jax.lax.fori_loop(0, steps, _iter, X)
    if transposed:
        X = jnp.swapaxes(X, -2, -1)
    return X.astype(orig_dtype)


class ULaCETState(NamedTuple):
    """Per-sequence globally shared fast-weight PyTree (compatible with `jax.lax.scan`)."""

    w_up: jax.Array       # (B, E, D, R)
    w_gate: jax.Array     # (B, E, D, R)
    w_down: jax.Array     # (B, E, R, D)
    anchor_up: jax.Array
    anchor_gate: jax.Array
    anchor_down: jax.Array
    fisher_up: jax.Array
    fisher_gate: jax.Array
    fisher_down: jax.Array

    def bytes_per_sequence(self) -> int:
        b = self.w_up.shape[0]
        total = sum(int(t.size) * int(t.dtype.itemsize) for t in self)
        return total // max(b, 1)


def _inv_softplus(val: float) -> float:
    return math.log(max(math.expm1(val), 1e-4))


class ULaCETMemoryPool(nnx.Module):
    """Globally Shared Elastic Large-Chunk Test-Time Training Memory Pool (uLaCET-MoE)."""

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        rank: int = 48,
        muon_steps: int = 5,
        init_lr: float = 0.08,
        elastic_weight: float = 0.05,
        fisher_ema: float = 0.90,
        anchor_ema: float = 0.90,
        bias_lr: float = 0.005,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.rank = rank
        self.muon_steps = muon_steps
        self.fisher_ema = fisher_ema
        self.anchor_ema = anchor_ema
        self.bias_lr = bias_lr

        keys = jax.random.split(rngs.params(), 8)
        scale = (1.0 / d_model) ** 0.5
        self.w_up_0 = nnx.Param(jax.random.normal(keys[0], (n_experts, d_model, rank), dtype=jnp.float32) * scale)
        self.w_gate_0 = nnx.Param(jax.random.normal(keys[1], (n_experts, d_model, rank), dtype=jnp.float32) * scale)
        self.w_down_0 = nnx.Param(jax.random.normal(keys[2], (n_experts, rank, d_model), dtype=jnp.float32) * (scale * 0.25))

        self.q_w = nnx.Param(_kaiming_uniform(keys[3], (d_model, d_model), d_model))
        self.k_w = nnx.Param(_kaiming_uniform(keys[4], (d_model, d_model), d_model))
        self.v_w = nnx.Param(_kaiming_uniform(keys[5], (d_model, d_model), d_model))
        self.out_w = nnx.Param(_kaiming_uniform(keys[6], (d_model, d_model), d_model))
        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.out_norm = RMSNorm(d_model)

        self.log_lr = nnx.Param(jnp.full((n_experts,), _inv_softplus(init_lr), dtype=jnp.float32))
        self.log_elastic = nnx.Param(jnp.full((n_experts,), _inv_softplus(elastic_weight), dtype=jnp.float32))

        self.router_w = nnx.Param(_kaiming_uniform(keys[7], (d_model, n_experts), d_model))
        self.expert_bias = BufferState(jnp.zeros((n_experts,), dtype=jnp.float32))
        self.last_load_frac = BufferState(jnp.full((n_experts,), 1.0 / n_experts, dtype=jnp.float32))

    def init_state(self, batch_size: int, dtype) -> ULaCETState:
        w_up = jnp.broadcast_to(self.w_up_0[...].astype(dtype)[None], (batch_size, *self.w_up_0[...].shape))
        w_gate = jnp.broadcast_to(self.w_gate_0[...].astype(dtype)[None], (batch_size, *self.w_gate_0[...].shape))
        w_down = jnp.broadcast_to(self.w_down_0[...].astype(dtype)[None], (batch_size, *self.w_down_0[...].shape))
        return ULaCETState(
            w_up=w_up,
            w_gate=w_gate,
            w_down=w_down,
            anchor_up=jax.lax.stop_gradient(w_up),
            anchor_gate=jax.lax.stop_gradient(w_gate),
            anchor_down=jax.lax.stop_gradient(w_down),
            fisher_up=jnp.zeros_like(w_up),
            fisher_gate=jnp.zeros_like(w_gate),
            fisher_down=jnp.zeros_like(w_down),
        )

    def _route(
        self,
        x: jax.Array,
        valid_mask: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        dt = x.dtype
        raw_scores = jax.nn.sigmoid(linear_proj(x, self.router_w[...], compute_dtype=dt).astype(jnp.float32))
        biased = raw_scores + self.expert_bias[...][None, None, :]
        _, topk_idx = jax.lax.top_k(biased, k=self.top_k)  # (B, C, K)
        topk_raw = jnp.take_along_axis(raw_scores, topk_idx, axis=-1)
        topk_w = topk_raw / jnp.maximum(jnp.sum(topk_raw, axis=-1, keepdims=True), 1e-8)

        # Pure functional load counts (no side effects inside jax.jit / value_and_grad!)
        flat_idx = jax.lax.stop_gradient(topk_idx).reshape(-1)
        if valid_mask is not None:
            w_cnt = jnp.broadcast_to(valid_mask.astype(jnp.float32)[..., None], topk_idx.shape).reshape(-1)
            counts = jnp.bincount(flat_idx, weights=w_cnt, length=self.n_experts).astype(jnp.float32)
            total = jnp.sum(w_cnt)
        else:
            counts = jnp.bincount(flat_idx, length=self.n_experts).astype(jnp.float32)
            total = jnp.asarray(float(flat_idx.size), dtype=jnp.float32)

        b, c, _ = raw_scores.shape
        weights = jnp.zeros_like(raw_scores)
        b_i = jnp.arange(b)[:, None, None]
        c_i = jnp.arange(c)[None, :, None]
        weights = weights.at[b_i, c_i, topk_idx].set(topk_w)
        if valid_mask is not None:
            weights = weights * valid_mask.astype(jnp.float32)[..., None]
        return weights.astype(dt), counts, total

    def read(
        self,
        x: jax.Array,
        state: ULaCETState,
        valid_mask: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        dt = x.dtype
        q = self.q_norm(linear_proj(x, self.q_w[...], compute_dtype=dt))
        route_w, counts, total = self._route(q, valid_mask=valid_mask)

        h_up = jnp.einsum("bcd,bedr->becr", q, state.w_up, preferred_element_type=jnp.float32).astype(dt)
        h_gate = jnp.einsum("bcd,bedr->becr", q, state.w_gate, preferred_element_type=jnp.float32).astype(dt)
        act = jax.nn.silu(h_gate) * h_up
        exp_out = jnp.einsum("becr,berd->becd", act, state.w_down, preferred_element_type=jnp.float32).astype(dt)

        out = jnp.einsum("bce,becd->bcd", route_w, exp_out, preferred_element_type=jnp.float32).astype(dt)
        out = linear_proj(self.out_norm(out), self.out_w[...], compute_dtype=dt)
        if valid_mask is not None:
            out = out * valid_mask.astype(dt)[..., None]
        return out, counts, total

    def update_chunk(
        self,
        keys_x: jax.Array,
        gap_targets: jax.Array,
        surprise_weights: jax.Array,
        state: ULaCETState,
        valid_mask: Optional[jax.Array] = None,
    ) -> Tuple[ULaCETState, jax.Array, jax.Array]:
        dt = keys_x.dtype
        k = self.k_norm(linear_proj(keys_x, self.k_w[...], compute_dtype=dt))
        v_target = linear_proj(gap_targets, self.v_w[...], compute_dtype=dt)
        route_w, counts, total = self._route(k, valid_mask=valid_mask)

        sw = jnp.clip(surprise_weights, 0.0, 4.0).astype(dt)[..., None]
        if valid_mask is not None:
            sw = sw * valid_mask.astype(dt)[..., None]
        eff_w = jnp.swapaxes(route_w * sw, 1, 2)  # (B, E, C)
        denom = jnp.maximum(jnp.sum(eff_w, axis=-1, keepdims=True), 1.0)

        h_up = jnp.einsum("bcd,bedr->becr", k, state.w_up, preferred_element_type=jnp.float32).astype(dt)
        h_gate = jnp.einsum("bcd,bedr->becr", k, state.w_gate, preferred_element_type=jnp.float32).astype(dt)
        sig_g = jax.nn.sigmoid(h_gate.astype(jnp.float32)).astype(dt)
        silu_g = h_gate * sig_g
        silu_grad = sig_g * (1.0 + h_gate * (1.0 - sig_g))
        act = silu_g * h_up
        pred = jnp.einsum("becr,berd->becd", act, state.w_down, preferred_element_type=jnp.float32).astype(dt)

        residual = (pred - v_target[:, None, :, :]) * (eff_w / denom)[..., None]

        g_down = jnp.einsum("becr,becd->berd", act, residual, preferred_element_type=jnp.float32).astype(dt)
        d_act = jnp.einsum("becd,berd->becr", residual, state.w_down, preferred_element_type=jnp.float32).astype(dt)
        g_up = jnp.einsum("bcd,becr->bedr", k, d_act * silu_g, preferred_element_type=jnp.float32).astype(dt)
        g_gate = jnp.einsum("bcd,becr->bedr", k, d_act * h_up * silu_grad, preferred_element_type=jnp.float32).astype(dt)

        o_up = newton_schulz_5(g_up, steps=self.muon_steps)
        o_gate = newton_schulz_5(g_gate, steps=self.muon_steps)
        o_down = newton_schulz_5(g_down, steps=self.muon_steps)

        active_exp = (jnp.sum(eff_w, axis=-1) > 1e-6).astype(dt)[:, :, None, None]
        lr = jax.nn.softplus(self.log_lr[...]).astype(dt)[None, :, None, None]
        lam_el = jax.nn.softplus(self.log_elastic[...]).astype(dt)[None, :, None, None]

        el_up = lam_el * jax.lax.stop_gradient(state.fisher_up) * (state.w_up - jax.lax.stop_gradient(state.anchor_up))
        el_gate = lam_el * jax.lax.stop_gradient(state.fisher_gate) * (state.w_gate - jax.lax.stop_gradient(state.anchor_gate))
        el_down = lam_el * jax.lax.stop_gradient(state.fisher_down) * (state.w_down - jax.lax.stop_gradient(state.anchor_down))

        new_w_up = state.w_up - active_exp * (lr * o_up + el_up)
        new_w_gate = state.w_gate - active_exp * (lr * o_gate + el_gate)
        new_w_down = state.w_down - active_exp * (lr * o_down + el_down)

        f_ema = self.fisher_ema
        a_ema = self.anchor_ema
        new_state = ULaCETState(
            w_up=new_w_up,
            w_gate=new_w_gate,
            w_down=new_w_down,
            anchor_up=jax.lax.stop_gradient(a_ema * state.anchor_up + (1.0 - a_ema) * new_w_up),
            anchor_gate=jax.lax.stop_gradient(a_ema * state.anchor_gate + (1.0 - a_ema) * new_w_gate),
            anchor_down=jax.lax.stop_gradient(a_ema * state.anchor_down + (1.0 - a_ema) * new_w_down),
            fisher_up=jax.lax.stop_gradient(f_ema * state.fisher_up + (1.0 - f_ema) * jnp.square(g_up)),
            fisher_gate=jax.lax.stop_gradient(f_ema * state.fisher_gate + (1.0 - f_ema) * jnp.square(g_gate)),
            fisher_down=jax.lax.stop_gradient(f_ema * state.fisher_down + (1.0 - f_ema) * jnp.square(g_down)),
        )
        return new_state, counts, total
