"""Full Continuum-4 (`C4v4`) & Baseline MoE Models in Native JAX / Flax NNX (TPU-Optimized).

Static-shape XLA design (zero dynamic lengths, zero host syncs inside `@jax.jit`):
    - `CausalGQAAttention`: Uses `jax.nn.dot_product_attention` in native `(B, T, H, Dh)` layout
      with built-in GQA, `is_causal=True`, and `local_window_size=(W-1, 0)` for SWA.
    - `_chunked_lm_cross_entropy`: Rematerialized (`jax.checkpoint`) `jax.lax.scan` over token
      chunks so `(B*T, vocab_size)` FP32 logits NEVER materialize in TPU HBM!
    - `Continuum4JaxModel`: Pruned v4 backbone (`NoChunk`/`FixedStride`, `NoEngram`), Phases 1–3,
      `SIGReg + Weak-SIGReg`, `mHC` Lane-1 split, normalized `world_r2`, and Stage-2 `uLaCET-MoE`
      chunk-scanned via `jax.lax.scan`.
    - `BaselineMoEJaxModel`: `transformer_moe` and `kda_moe` with `jax.lax.ragged_dot` on all layers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from continuum4_jax.config import BaselineJaxConfig, C4JaxConfig, resolve_dtype
from continuum4_jax.memory import KDALinearAttention, ULaCETMemoryPool, ULaCETState
from continuum4_jax.mhc import BufferState, IterAdaLN, MHCStreamMixer, RMSNorm, linear_proj
from continuum4_jax.routing import AuxLossFreeMoE, CausalBucketedDepthRouter, SwiGLUExpert
from continuum4_jax.sigreg import SIGRegLoss

_ModuleList = getattr(nnx, "List", list)


def _kaiming_uniform(key: jax.Array, shape: Tuple[int, ...], fan_in: int) -> jax.Array:
    bound = 1.0 / math.sqrt(max(fan_in, 1))
    return jax.random.uniform(key, shape, dtype=jnp.float32, minval=-bound, maxval=bound)


# ===========================================================================
# Rotary Positional Embeddings + Causal GQA / SWA (Native B, T, H, Dh)
# ===========================================================================

def _rope_cos_sin(seq_len: int, dim: int, base: float = 10000.0, dtype=jnp.float32) -> Tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (base ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / float(dim)))
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)  # (T, D/2)
    emb = jnp.concatenate([freqs, freqs], axis=-1)  # (T, D)
    return jnp.cos(emb)[None, :, None, :].astype(dtype), jnp.sin(emb)[None, :, None, :].astype(dtype)


def _apply_rope_bthd(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply rotary embeddings to x of shape (B, T, H, D_head)."""
    x1, x2 = jnp.split(x, 2, axis=-1)
    rotated = jnp.concatenate([-x2, x1], axis=-1)
    return (x * cos) + (rotated * sin)


class CausalGQAAttention(nnx.Module):
    """Causal GQA with native `jax.nn.dot_product_attention`, optional SWA, and MoR shared-KV."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        window_size: Optional[int] = None,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % self.n_kv_heads == 0
        self.d_head = d_model // n_heads
        self.window_size = window_size

        k1, k2, k3, k4 = jax.random.split(rngs.params(), 4)
        self.q_w = nnx.Param(_kaiming_uniform(k1, (d_model, n_heads * self.d_head), d_model))
        self.k_w = nnx.Param(_kaiming_uniform(k2, (d_model, self.n_kv_heads * self.d_head), d_model))
        self.v_w = nnx.Param(_kaiming_uniform(k3, (d_model, self.n_kv_heads * self.d_head), d_model))
        self.o_w = nnx.Param(_kaiming_uniform(k4, (n_heads * self.d_head, d_model), n_heads * self.d_head))

    def __call__(
        self,
        x: jax.Array,
        shared_kv: Optional[Tuple[jax.Array, jax.Array]] = None,
        query_active_mask: Optional[jax.Array] = None,
        compute_dtype=None,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        b, t, _ = x.shape
        cos, sin = _rope_cos_sin(t, self.d_head, dtype=dt)

        q = linear_proj(x, self.q_w[...], compute_dtype=dt).reshape(b, t, self.n_heads, self.d_head)
        q = _apply_rope_bthd(q, cos, sin)

        if shared_kv is not None:
            k, v = shared_kv
        else:
            k = linear_proj(x, self.k_w[...], compute_dtype=dt).reshape(b, t, self.n_kv_heads, self.d_head)
            v = linear_proj(x, self.v_w[...], compute_dtype=dt).reshape(b, t, self.n_kv_heads, self.d_head)
            k = _apply_rope_bthd(k, cos, sin)
            shared_kv = (k, v)

        # Native GQA + causal + sliding window (B, T, H, Dh) — zero repeat_interleave copy!
        if self.window_size is not None and self.window_size < t:
            out = jax.nn.dot_product_attention(
                q, k, v, is_causal=True, local_window_size=(self.window_size - 1, 0)
            )
        else:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True)

        out = linear_proj(out.reshape(b, t, self.d_model), self.o_w[...], compute_dtype=dt)
        if query_active_mask is not None:
            out = out * query_active_mask.astype(dt)[..., None]
        return out, shared_kv


# ===========================================================================
# Rematerialized Chunked LM Cross-Entropy (Saves >6 GB HBM at B=64, V=50257!)
# ===========================================================================

def _chunked_lm_cross_entropy(
    hidden: jax.Array,
    emb_weight: jax.Array,
    targets: jax.Array,
    chunk_tokens: int = 1024,
    compute_dtype=jnp.bfloat16,
) -> jax.Array:
    """Exact cross-entropy via `jax.checkpoint` + `jax.lax.scan` (never keeps full logits in HBM)."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    w_dt = emb_weight.astype(compute_dtype)

    if n_tok <= chunk_tokens:
        logits = jax.lax.dot_general(
            h_flat.astype(compute_dtype), w_dt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        valid = (t_flat != -100).astype(jnp.float32)
        safe_t = jnp.where(t_flat != -100, t_flat, 0)
        lp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(lp, safe_t[:, None], axis=-1).squeeze(-1)
        return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    pad = (chunk_tokens - (n_tok % chunk_tokens)) % chunk_tokens
    if pad > 0:
        h_flat = jnp.pad(h_flat, ((0, pad), (0, 0)))
        t_flat = jnp.pad(t_flat, ((0, pad),), constant_values=-100)

    n_chunks = h_flat.shape[0] // chunk_tokens
    h_chunks = h_flat.reshape(n_chunks, chunk_tokens, hidden.shape[-1])
    t_chunks = t_flat.reshape(n_chunks, chunk_tokens)

    @jax.checkpoint
    def _chunk_fn(carry, pair):
        loss_sum, valid_sum = carry
        hc, tc = pair
        lc = jax.lax.dot_general(
            hc.astype(compute_dtype), w_dt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        valid = (tc != -100).astype(jnp.float32)
        safe_t = jnp.where(tc != -100, tc, 0)
        lp = jax.nn.log_softmax(lc, axis=-1)
        nll = -jnp.take_along_axis(lp, safe_t[:, None], axis=-1).squeeze(-1)
        return (loss_sum + jnp.sum(nll * valid), valid_sum + jnp.sum(valid)), None

    (loss_total, valid_total), _ = jax.lax.scan(
        _chunk_fn, (jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32)), (h_chunks, t_chunks)
    )
    return loss_total / jnp.maximum(valid_total, 1.0)


# ===========================================================================
# Tier 0 Peripheral Block & Static Concept Bridge
# ===========================================================================

class PeripheralBlock(nnx.Module):
    """Uniform Tier-0 token block (KDA linear attention or local SWA)."""

    def __init__(
        self,
        d_tok: int,
        n_heads: int,
        use_swa: bool = False,
        swa_window: int = 128,
        kda_chunk_size: int = 32,
        eps: float = 1e-6,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        self.use_swa = use_swa
        self.norm1 = RMSNorm(d_tok, eps=eps)
        if use_swa:
            self.mixer = CausalGQAAttention(d_tok, n_heads=n_heads, n_kv_heads=n_heads, window_size=swa_window, rngs=rngs)
        else:
            self.mixer = KDALinearAttention(d_tok, n_heads=n_heads, chunk_size=kda_chunk_size, rngs=rngs)
        self.norm2 = RMSNorm(d_tok, eps=eps)
        self.ffn = SwiGLUExpert(d_tok, int(d_tok * 2.5), rngs=rngs)

    def __call__(self, x: jax.Array, compute_dtype=None) -> jax.Array:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        y, _ = self.mixer(self.norm1(x), compute_dtype=dt)
        x = x + y.astype(x.dtype)
        x = x + self.ffn(self.norm2(x), compute_dtype=dt).astype(x.dtype)
        return x


class StaticConceptBridge(nnx.Module):
    """Static-shape token <-> concept bridge (`none` or causal `fixed_stride`, zero dynamic sync)."""

    def __init__(self, d_tok: int, d_model: int, mode: str = "none", target_ratio: float = 4.0, *, rngs: nnx.Rngs) -> None:
        self.mode = mode
        self.stride = max(int(round(target_ratio)), 1) if mode == "fixed_stride" else 1
        self.pre_core_norm = RMSNorm(d_tok)
        k1, k2, k3 = jax.random.split(rngs.params(), 3)
        self.enc_to_core_w = nnx.Param(_kaiming_uniform(k1, (d_tok, d_model), d_tok))
        self.core_to_dec_w = nnx.Param(_kaiming_uniform(k2, (d_model, d_tok), d_model))
        self.res_proj_w = nnx.Param(_kaiming_uniform(k3, (d_tok, d_tok), d_tok))

    def chunk(self, h_tok: jax.Array, compute_dtype=None) -> jax.Array:
        dt = compute_dtype if compute_dtype is not None else h_tok.dtype
        if self.mode == "fixed_stride" and self.stride > 1:
            h_sel = h_tok[:, :: self.stride, :]
            return linear_proj(self.pre_core_norm(h_sel), self.enc_to_core_w[...], compute_dtype=dt)
        return linear_proj(self.pre_core_norm(h_tok), self.enc_to_core_w[...], compute_dtype=dt)

    def dechunk(self, refined: jax.Array, h_tok_res: jax.Array, compute_dtype=None) -> jax.Array:
        dt = compute_dtype if compute_dtype is not None else h_tok_res.dtype
        if self.mode == "fixed_stride" and self.stride > 1:
            t = h_tok_res.shape[1]
            cid = jnp.arange(t) // self.stride
            tok_core = refined[:, cid, :]
        else:
            tok_core = refined
        return linear_proj(h_tok_res, self.res_proj_w[...], compute_dtype=dt) + linear_proj(tok_core, self.core_to_dec_w[...], compute_dtype=dt)


# ===========================================================================
# Tier 1 Cognitive Core Block (4-Lane mHC + IterAdaLN + ragged_dot MoE + uLaCET)
# ===========================================================================

class CoreMHCLayer(nnx.Module):
    """One shared layer of the 4-Lane mHC Looped Cognitive Core."""

    def __init__(self, cfg: C4JaxConfig, *, rngs: nnx.Rngs) -> None:
        self.use_mhc = cfg.use_mhc
        self.n_lanes = cfg.n_lanes if cfg.use_mhc else 1
        self.n_fast_experts = cfg.n_fast_experts

        self.attn_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps, rngs=rngs)
        self.attn = CausalGQAAttention(cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, rngs=rngs)
        self.mhc_attn = MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride, rngs=rngs) if cfg.use_mhc else None

        self.mem_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps, rngs=rngs)
        self.mhc_mem = MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride, rngs=rngs) if cfg.use_mhc else None

        self.moe_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps, rngs=rngs)
        self.moe = AuxLossFreeMoE(
            d_model=cfg.d_model,
            d_expert=cfg.moe_expert_dim,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=cfg.n_shared_experts,
            top_k=cfg.moe_top_k,
            bias_lr=cfg.moe_bias_lr,
            use_ragged_dot=cfg.use_ragged_dot,
            rngs=rngs,
        )
        self.mhc_moe = MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride, rngs=rngs) if cfg.use_mhc else None

    def _apply_subblock(
        self,
        lanes: jax.Array,
        mixer: Optional[MHCStreamMixer],
        adaln: IterAdaLN,
        loop_idx: int,
        active_mask: Optional[jax.Array],
        fn,
    ) -> jax.Array:
        if mixer is not None:
            h_pre, h_post, h_res = mixer.compute_maps(lanes, loop_idx=loop_idx)
            x_in = mixer.read(lanes, h_pre)
            x_norm, gate = adaln(x_in, loop_idx)
            delta = fn(x_norm)
            updated = mixer.write(lanes, delta, h_post, h_res, gate=gate)
        else:
            x_in = lanes[:, :, 0, :]
            x_norm, gate = adaln(x_in, loop_idx)
            delta = fn(x_norm) * gate
            updated = (x_in + delta)[:, :, None, :]
        if active_mask is None:
            return updated
        return jnp.where(active_mask[..., None, None], updated, lanes)

    def __call__(
        self,
        lanes: jax.Array,
        loop_idx: int,
        active_mask: Optional[jax.Array],
        shared_kv: Optional[Tuple[jax.Array, jax.Array]],
        fast_pool: Optional[ULaCETMemoryPool],
        fast_state: Optional[ULaCETState],
        compute_dtype=None,
    ) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array], jax.Array, jax.Array, jax.Array, jax.Array]:
        dt = compute_dtype if compute_dtype is not None else lanes.dtype
        kv_box: List[Optional[Tuple[jax.Array, jax.Array]]] = [shared_kv]

        def run_attn(xn):
            out, kv = self.attn(xn, shared_kv=kv_box[0], query_active_mask=active_mask, compute_dtype=dt)
            kv_box[0] = kv
            return out

        lanes = self._apply_subblock(lanes, self.mhc_attn, self.attn_adaln, loop_idx, active_mask, run_attn)

        fast_cnt = jnp.zeros((self.n_fast_experts,), dtype=jnp.float32)
        fast_tot = jnp.zeros((), dtype=jnp.float32)
        if fast_pool is not None and fast_state is not None:
            f_box = [fast_cnt, fast_tot]

            def run_mem(xn):
                out, fc, ft = fast_pool.read(xn, fast_state, valid_mask=active_mask)
                f_box[0] = fc
                f_box[1] = ft
                return out

            lanes = self._apply_subblock(lanes, self.mhc_mem, self.mem_adaln, loop_idx, active_mask, run_mem)
            fast_cnt, fast_tot = f_box[0], f_box[1]

        m_box: List[Optional[jax.Array]] = [None, None]

        def run_moe(xn):
            out, mc, mt = self.moe(xn, active_mask=active_mask, compute_dtype=dt)
            m_box[0] = mc
            m_box[1] = mt
            return out

        lanes = self._apply_subblock(lanes, self.mhc_moe, self.moe_adaln, loop_idx, active_mask, run_moe)
        assert kv_box[0] is not None and m_box[0] is not None and m_box[1] is not None
        return lanes, kv_box[0], m_box[0], m_box[1], fast_cnt, fast_tot


class MultiHorizonWorldHead(nnx.Module):
    """Parallel multi-horizon latent concept predictor."""

    def __init__(self, d_model: int, horizons: Tuple[int, ...] = (1, 2, 4), *, rngs: nnx.Rngs) -> None:
        self.horizons = horizons
        self.norm = RMSNorm(d_model)
        self.w1_list = _ModuleList()
        self.w2_list = _ModuleList()
        for _ in horizons:
            k1, k2 = jax.random.split(rngs.params(), 2)
            self.w1_list.append(nnx.Param(_kaiming_uniform(k1, (d_model, d_model), d_model)))
            self.w2_list.append(nnx.Param(_kaiming_uniform(k2, (d_model, d_model), d_model)))

    def __call__(self, z_world: jax.Array, compute_dtype=None) -> List[jax.Array]:
        dt = compute_dtype if compute_dtype is not None else z_world.dtype
        h = self.norm(z_world)
        preds = []
        for w1, w2 in zip(self.w1_list, self.w2_list):
            hid = jax.nn.silu(linear_proj(h, w1[...], compute_dtype=dt))
            preds.append(linear_proj(hid, w2[...], compute_dtype=dt))
        return preds


# ===========================================================================
# Complete Static-Shape Continuum-4 v4 JAX Model
# ===========================================================================

def _sample_diag_rows_jax(t: jax.Array, max_rows: int = 512) -> jax.Array:
    flat = jax.lax.stop_gradient(t).reshape(-1, t.shape[-1])
    n = flat.shape[0]
    if n > max_rows:
        stride = max(n // max_rows, 1)
        flat = flat[::stride][:max_rows]
    return flat.astype(jnp.float32)


class Continuum4JaxModel(nnx.Module):
    """Pruned static-shape Continuum-4 (`C4v4`) in Flax NNX for TPU v6e / v5e / CPU."""

    def __init__(self, cfg: C4JaxConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.compute_dtype = resolve_dtype(cfg.compute_dtype)

        self.tok_emb = nnx.Param(jax.random.normal(rngs.params(), (cfg.vocab_size, cfg.d_tok), dtype=jnp.float32) * 0.02)

        self.enc_blocks = _ModuleList([
            PeripheralBlock(
                d_tok=cfg.d_tok,
                n_heads=cfg.codec_n_heads,
                use_swa=(cfg.codec_all_attn or (i == cfg.n_codec_enc_layers - 1 and cfg.n_codec_enc_layers >= 2)),
                swa_window=cfg.codec_swa_window,
                kda_chunk_size=cfg.kda_chunk_size,
                eps=cfg.rms_norm_eps,
                rngs=rngs,
            )
            for i in range(cfg.n_codec_enc_layers)
        ])

        self.chunker = StaticConceptBridge(
            d_tok=cfg.d_tok,
            d_model=cfg.d_model,
            mode=cfg.chunking_mode,
            target_ratio=cfg.target_compression_ratio,
            rngs=rngs,
        )

        self.ce_adapter_w = (
            nnx.Param(_kaiming_uniform(rngs.params(), (cfg.d_model, cfg.d_model), cfg.d_model))
            if cfg.detach_ce_at_concept
            else None
        )

        # Pillar 3: SIGReg + causal slow prior + multi-horizon world head
        self.sigreg = SIGRegLoss(
            num_slices=cfg.sigreg_num_slices,
            num_knots=cfg.sigreg_num_knots,
            max_ep_samples=cfg.sigreg_max_ep_samples,
        )
        self.slow_prior_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        ks1, ks2 = jax.random.split(rngs.params(), 2)
        self.slow_prior_w1 = nnx.Param(_kaiming_uniform(ks1, (cfg.d_model, cfg.d_model), cfg.d_model))
        self.slow_prior_w2 = nnx.Param(_kaiming_uniform(ks2, (cfg.d_model, cfg.d_model), cfg.d_model))
        self.world_head = MultiHorizonWorldHead(cfg.d_model, horizons=cfg.world_horizons, rngs=rngs)

        # Tier 1: 4-Lane mHC Looped Cognitive Core
        self.n_lanes = cfg.n_lanes if cfg.use_mhc else 1
        kl1, kl2 = jax.random.split(rngs.params(), 2)
        self.lane_init_w = nnx.Param(_kaiming_uniform(kl1, (cfg.d_model, self.n_lanes * cfg.d_model), cfg.d_model))
        self.core_layers = _ModuleList([CoreMHCLayer(cfg, rngs=rngs) for _ in range(cfg.n_core_layers)])
        self.lane_readout_w = nnx.Param(_kaiming_uniform(kl2, (self.n_lanes * cfg.d_model, cfg.d_model), self.n_lanes * cfg.d_model))
        self.core_out_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.depth_router = CausalBucketedDepthRouter(
            d_model=cfg.d_model,
            max_loops=cfg.max_loops,
            target_fracs=cfg.loop_target_fracs,
            mode=cfg.depth_routing_mode,
            delta_weight=cfg.depth_priority_delta_weight,
            bias_lr=cfg.depth_bias_lr,
            rngs=rngs,
        )

        # Stage 2: uLaCET-MoE fast-weight memory pool
        self.fast_pool = (
            ULaCETMemoryPool(
                d_model=cfg.d_model,
                n_experts=cfg.n_fast_experts,
                top_k=cfg.fast_top_k,
                rank=cfg.fast_rank,
                muon_steps=cfg.fast_muon_steps,
                init_lr=cfg.fast_init_lr,
                elastic_weight=cfg.fast_elastic_weight,
                fisher_ema=cfg.fast_fisher_ema,
                anchor_ema=cfg.fast_anchor_ema,
                bias_lr=cfg.moe_bias_lr,
                rngs=rngs,
            )
            if cfg.use_ulacet_memory
            else None
        )

        self.dec_blocks = _ModuleList([
            PeripheralBlock(
                d_tok=cfg.d_tok,
                n_heads=cfg.codec_n_heads,
                use_swa=(cfg.codec_all_attn or (i == 0 and cfg.n_codec_dec_layers >= 2)),
                swa_window=cfg.codec_swa_window,
                kda_chunk_size=cfg.kda_chunk_size,
                eps=cfg.rms_norm_eps,
                rngs=rngs,
            )
            for i in range(cfg.n_codec_dec_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_tok, eps=cfg.rms_norm_eps)

    def _run_core_chunk(
        self,
        concepts: jax.Array,
        surprise: jax.Array,
        fast_state: Optional[ULaCETState],
        n_loops: int,
        use_ulacet: bool,
        training: bool,
        rng_key: jax.Array,
    ):
        dt = self.compute_dtype
        b, m, d = concepts.shape
        lanes = linear_proj(concepts, self.lane_init_w[...], compute_dtype=dt).reshape(b, m, self.n_lanes, d)
        lanes = lanes.at[:, :, 0, :].add(concepts.astype(dt))

        fast_pool = self.fast_pool if use_ulacet else None
        shared_kvs: List[Optional[Tuple[jax.Array, jax.Array]]] = [None] * len(self.core_layers)
        active_mask = jnp.ones((b, m), dtype=jnp.bool_)
        state_delta = jnp.zeros_like(surprise)

        n_cl = len(self.core_layers)
        moe_cnt_acc = jnp.zeros((n_cl, self.cfg.n_routed_experts), dtype=jnp.float32)
        moe_tot_acc = jnp.zeros((n_cl,), dtype=jnp.float32)
        fast_cnt_acc = jnp.zeros((self.cfg.n_fast_experts,), dtype=jnp.float32)
        fast_tot_acc = jnp.zeros((), dtype=jnp.float32)
        depth_act_acc = jnp.zeros((self.cfg.max_loops,), dtype=jnp.float32)
        depth_val_acc = jnp.zeros((self.cfg.max_loops,), dtype=jnp.float32)

        world_lane_idx = 1 if self.n_lanes >= 2 else 0
        mem_lane_idx = 2 if self.n_lanes >= 3 else 0
        loop_world_preds: List[List[jax.Array]] = []

        loop_keys = jax.random.split(rng_key, max(n_loops, 1))
        for k in range(n_loops):
            if k > 0:
                lane_summary = jnp.mean(lanes, axis=-2)
                priority = self.depth_router.compute_priority(surprise, state_delta, lane_summary, rng_key=loop_keys[k])
                active_mask, d_act, d_val = self.depth_router.select_active_mask(k, priority, active_mask)
                depth_act_acc = depth_act_acc.at[k].add(d_act)
                depth_val_acc = depth_val_acc.at[k].add(d_val)

                if self.cfg.trm_detached_loops and training:
                    if self.cfg.depth_routing_mode == "uniform":
                        lanes = jax.lax.stop_gradient(lanes)
                    else:
                        lanes = jnp.where(active_mask[..., None, None], jax.lax.stop_gradient(lanes), lanes)
                    shared_kvs = [
                        (jax.lax.stop_gradient(kv[0]), jax.lax.stop_gradient(kv[1])) if kv is not None else None
                        for kv in shared_kvs
                    ]

            is_full_active = (k == 0) or (self.cfg.depth_routing_mode == "uniform")
            layer_active_arg = None if is_full_active else active_mask

            prev_lanes = lanes
            for li, layer in enumerate(self.core_layers):
                lanes, kv, mc, mt, fc, ft = layer(
                    lanes=lanes,
                    loop_idx=k,
                    active_mask=layer_active_arg,
                    shared_kv=shared_kvs[li],
                    fast_pool=fast_pool,
                    fast_state=fast_state,
                    compute_dtype=dt,
                )
                if k == 0:
                    shared_kvs[li] = kv
                moe_cnt_acc = moe_cnt_acc.at[li].add(mc)
                moe_tot_acc = moe_tot_acc.at[li].add(mt)
                fast_cnt_acc = fast_cnt_acc + fc
                fast_tot_acc = fast_tot_acc + ft

            if k + 1 < n_loops:
                prev_f = jax.lax.stop_gradient(prev_lanes).astype(jnp.float32)
                cur_f = jax.lax.stop_gradient(lanes).astype(jnp.float32)
                prev_norm = jnp.maximum(jnp.linalg.norm(prev_f, axis=(-2, -1)), 1e-4)
                state_delta = jnp.linalg.norm(cur_f - prev_f, axis=(-2, -1)) / prev_norm

            if self.cfg.use_world_model:
                loop_world_preds.append(self.world_head(lanes[:, :, world_lane_idx, :], compute_dtype=dt))

        refined = self.core_out_norm(linear_proj(lanes.reshape(b, m, self.n_lanes * d), self.lane_readout_w[...], compute_dtype=dt))
        z_world_final = lanes[:, :, world_lane_idx, :]
        z_mem_final = lanes[:, :, mem_lane_idx, :]
        final_preds = loop_world_preds[-1] if loop_world_preds else []
        step1_preds = [lp[0] for lp in loop_world_preds] if loop_world_preds else []
        stats = (moe_cnt_acc, moe_tot_acc, fast_cnt_acc, fast_tot_acc, depth_act_acc, depth_val_acc)
        return refined, final_preds, step1_preds, z_world_final, z_mem_final, stats

    def _compute_world_loss(self, preds: List[jax.Array], targets: jax.Array) -> jax.Array:
        m = targets.shape[1]
        total = jnp.zeros((), dtype=jnp.float32)
        w_sum = 0.0
        for delta, w, pred in zip(self.cfg.world_horizons, self.cfg.world_horizon_weights, preds):
            if m <= delta:
                continue
            p_s = pred[:, :-delta, :].astype(jnp.float32)
            t_raw = targets[:, delta:, :]
            t_s = (jax.lax.stop_gradient(t_raw) if self.cfg.world_detach_target else t_raw).astype(jnp.float32)
            total = total + float(w) * jnp.mean(jnp.square(p_s - t_s))
            w_sum += float(w)
        return total / max(w_sum, 1.0)

    def _compute_world_r2(self, preds: List[jax.Array], targets: jax.Array) -> Dict[str, jax.Array]:
        if not preds:
            return {}
        m = targets.shape[1]
        out: Dict[str, jax.Array] = {}
        r2s = []
        for delta, pred in zip(self.cfg.world_horizons, preds):
            if m <= delta:
                continue
            p_s = jax.lax.stop_gradient(pred[:, :-delta, :]).astype(jnp.float32)
            t_s = jax.lax.stop_gradient(targets[:, delta:, :]).astype(jnp.float32)
            mse = jnp.mean(jnp.square(p_s - t_s))
            t_flat = t_s.reshape(-1, t_s.shape[-1])
            var = jnp.maximum(jnp.mean(jnp.square(t_flat - jnp.mean(t_flat, axis=0, keepdims=True))), 1e-8)
            r2 = 1.0 - mse / var
            if delta == self.cfg.world_horizons[0]:
                out[f"world_r2_h{delta}"] = r2
            r2s.append(r2)
        if r2s:
            out["world_r2_mean"] = sum(r2s) / float(len(r2s))
        return out

    def __call__(
        self,
        input_ids: jax.Array,
        targets: Optional[jax.Array] = None,
        *,
        training: bool = False,
        need_logits: bool = True,
        return_diag_tensors: bool = False,
        phase_override: Optional[int] = None,
        rng_key: Optional[jax.Array] = None,
        sigreg_u_override: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        dt = self.compute_dtype
        b, t = input_ids.shape
        key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
        k_core, k_sig = jax.random.split(key)

        eff_phase = self.cfg.phase if phase_override is None else phase_override
        n_loops = 1 if eff_phase <= 1 else self.cfg.max_loops
        use_ulacet = bool(self.cfg.use_ulacet_memory and eff_phase >= 3 and self.fast_pool is not None)

        # Tier 0 Encoder
        h = self.tok_emb[...][input_ids].astype(dt)
        for blk in self.enc_blocks:
            h = blk(h, compute_dtype=dt)

        concepts = self.chunker.chunk(h, compute_dtype=dt)  # (B, M, D)
        m_total = concepts.shape[1]

        # Unified Causal Slow Prior & Predictive Gap
        c_prev = jnp.pad(concepts[:, :-1, :], ((0, 0), (1, 0), (0, 0)))
        sp_h = jax.nn.silu(linear_proj(self.slow_prior_norm(c_prev), self.slow_prior_w1[...], compute_dtype=dt))
        c_hat_slow = linear_proj(sp_h, self.slow_prior_w2[...], compute_dtype=dt).at[:, 0, :].set(0.0)
        predictive_gap = concepts - c_hat_slow
        surprise = jnp.linalg.norm(jax.lax.stop_gradient(predictive_gap).astype(jnp.float32), axis=-1) / math.sqrt(self.cfg.d_model)

        if m_total > 1:
            sp_diff = c_hat_slow[:, 1:, :].astype(jnp.float32) - jax.lax.stop_gradient(concepts[:, 1:, :]).astype(jnp.float32)
            slow_prior_loss = jnp.mean(jnp.square(sp_diff))
        else:
            slow_prior_loss = jnp.zeros((), dtype=jnp.float32)

        # Tier 1 Cognitive Core (chunk-scanned via `jax.lax.scan` when divisible!)
        fast_state_bytes = 0
        if use_ulacet or self.cfg.chunk_core_always:
            chunk_c = max(self.cfg.fast_chunk_concepts, 1)
            init_fs = self.fast_pool.init_state(b, dt) if use_ulacet else None
            if init_fs is not None:
                fast_state_bytes = init_fs.bytes_per_sequence()

            if m_total % chunk_c == 0 and m_total > chunk_c:
                n_ch = m_total // chunk_c
                ch_keys = jax.random.split(k_core, n_ch)
                scan_xs = (
                    jnp.swapaxes(concepts.reshape(b, n_ch, chunk_c, self.cfg.d_model), 0, 1),
                    jnp.swapaxes(surprise.reshape(b, n_ch, chunk_c), 0, 1),
                    jnp.swapaxes(predictive_gap.reshape(b, n_ch, chunk_c, self.cfg.d_model), 0, 1),
                    jnp.swapaxes(c_hat_slow.reshape(b, n_ch, chunk_c, self.cfg.d_model), 0, 1),
                    ch_keys,
                )

                def _ulacet_scan(fs, inp):
                    c_sub, s_sub, e_sub, ch_sub, ck = inp
                    ref_s, preds_s, s1_s, zw_s, zm_s, st = self._run_core_chunk(
                        c_sub, s_sub, fs if use_ulacet else None, n_loops, use_ulacet, training, ck
                    )
                    mc, mt, fc, ft, da, dv = st
                    if use_ulacet and self.fast_pool is not None:
                        if self.cfg.fast_deep_write:
                            wk = c_sub + 0.5 * zm_s
                            wt = (e_sub + 0.5 * (zm_s - ch_sub)) if self.cfg.fast_write_surprise_only else (c_sub + 0.5 * zm_s)
                        else:
                            wk = c_sub
                            wt = e_sub if self.cfg.fast_write_surprise_only else c_sub
                        s_gate = (
                            2.0 * jax.nn.sigmoid((s_sub - 0.75) * 2.0)
                            if self.cfg.fast_write_surprise_only
                            else jnp.ones_like(s_sub)
                        )
                        fs, wfc, wft = self.fast_pool.update_chunk(wk, wt, s_gate, fs)
                        fc = fc + wfc
                        ft = ft + wft
                    return fs, (ref_s, zw_s, preds_s, s1_s, (mc, mt, fc, ft, da, dv))

                _, (ref_seq, zw_seq, preds_seq, s1_seq, stats_seq) = jax.lax.scan(_ulacet_scan, init_fs, scan_xs)
                refined = jnp.swapaxes(ref_seq, 0, 1).reshape(b, m_total, self.cfg.d_model)
                z_world_all = jnp.swapaxes(zw_seq, 0, 1).reshape(b, m_total, self.cfg.d_model)
                world_preds = [jnp.swapaxes(p, 0, 1).reshape(b, m_total, self.cfg.d_model) for p in preds_seq] if self.cfg.use_world_model else []
                step1_per_loop = [jnp.swapaxes(p, 0, 1).reshape(b, m_total, self.cfg.d_model) for p in s1_seq] if self.cfg.use_world_model else []
                core_stats = tuple(jnp.sum(x, axis=0) for x in stats_seq)
            else:
                fs = init_fs
                ref_l, zw_l = [], []
                p_l: List[List[jax.Array]] = [[] for _ in self.cfg.world_horizons]
                s1_l: List[List[jax.Array]] = [[] for _ in range(n_loops)]
                stat_acc = None
                starts = list(range(0, m_total, chunk_c))
                ckeys = jax.random.split(k_core, len(starts))
                for ci, start in enumerate(starts):
                    end = min(start + chunk_c, m_total)
                    c_sub = concepts[:, start:end, :]
                    s_sub = surprise[:, start:end]
                    e_sub = predictive_gap[:, start:end, :]
                    ch_sub = c_hat_slow[:, start:end, :]
                    ref_s, preds_s, s1_s, zw_s, zm_s, st = self._run_core_chunk(
                        c_sub, s_sub, fs if use_ulacet else None, n_loops, use_ulacet, training, ckeys[ci]
                    )
                    mc, mt, fc, ft, da, dv = st
                    if use_ulacet and self.fast_pool is not None:
                        if self.cfg.fast_deep_write:
                            wk = c_sub + 0.5 * zm_s
                            wt = (e_sub + 0.5 * (zm_s - ch_sub)) if self.cfg.fast_write_surprise_only else (c_sub + 0.5 * zm_s)
                        else:
                            wk = c_sub
                            wt = e_sub if self.cfg.fast_write_surprise_only else c_sub
                        s_gate = (
                            2.0 * jax.nn.sigmoid((s_sub - 0.75) * 2.0)
                            if self.cfg.fast_write_surprise_only
                            else jnp.ones_like(s_sub)
                        )
                        fs, wfc, wft = self.fast_pool.update_chunk(wk, wt, s_gate, fs)
                        fc = fc + wfc
                        ft = ft + wft
                    cur_st = (mc, mt, fc, ft, da, dv)
                    stat_acc = cur_st if stat_acc is None else tuple(a + b_ for a, b_ in zip(stat_acc, cur_st))
                    ref_l.append(ref_s)
                    zw_l.append(zw_s)
                    for hi, ph in enumerate(preds_s):
                        p_l[hi].append(ph)
                    for li, pl in enumerate(s1_s):
                        s1_l[li].append(pl)
                refined = jnp.concatenate(ref_l, axis=1)
                z_world_all = jnp.concatenate(zw_l, axis=1)
                world_preds = [jnp.concatenate(pc, axis=1) for pc in p_l] if self.cfg.use_world_model else []
                step1_per_loop = [jnp.concatenate(lc, axis=1) for lc in s1_l] if self.cfg.use_world_model else []
                core_stats = stat_acc
        else:
            refined, world_preds, step1_per_loop, z_world_all, _, core_stats = self._run_core_chunk(
                concepts, surprise, None, n_loops, False, training, k_core
            )

        # Tier 0 Decoder
        if self.ce_adapter_w is not None:
            r_det = jax.lax.stop_gradient(refined)
            core_for_dec = linear_proj(r_det, self.ce_adapter_w[...], compute_dtype=dt) + r_det
        else:
            core_for_dec = refined
        h_dec = self.chunker.dechunk(core_for_dec, h, compute_dtype=dt)
        for blk in self.dec_blocks:
            h_dec = blk(h_dec, compute_dtype=dt)
        h_final = self.final_norm(h_dec)

        out: Dict[str, Any] = {
            "core_stats": core_stats,
            "fast_state_mb_per_seq": float(fast_state_bytes) / (1024.0 * 1024.0),
            "compression_ratio": float(t) / float(max(m_total, 1)),
        }

        if targets is None:
            out["logits"] = jax.lax.dot_general(
                h_final.astype(dt), self.tok_emb[...].astype(dt),
                (((h_final.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            return out

        if need_logits:
            logits = jax.lax.dot_general(
                h_final.astype(dt), self.tok_emb[...].astype(dt),
                (((h_final.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            t_flat = targets.reshape(-1)
            valid = (t_flat != -100).astype(jnp.float32)
            safe_t = jnp.where(t_flat != -100, t_flat, 0)
            lp = jax.nn.log_softmax(logits.reshape(-1, logits.shape[-1]), axis=-1)
            nll = -jnp.take_along_axis(lp, safe_t[:, None], axis=-1).squeeze(-1)
            ce_loss = jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)
            out["logits"] = logits
        else:
            ce_loss = _chunked_lm_cross_entropy(
                h_final, self.tok_emb[...], targets, chunk_tokens=self.cfg.ce_chunk_tokens, compute_dtype=dt
            )
            out["logits"] = None

        manifold_tensor = z_world_all if self.cfg.sigreg_on_world_lane else concepts
        sigreg_loss = (
            self.sigreg(manifold_tensor, key=k_sig, u_override=sigreg_u_override)
            if self.cfg.use_sigreg
            else jnp.zeros((), dtype=jnp.float32)
        )
        world_loss = (
            self._compute_world_loss(world_preds, manifold_tensor) + 0.5 * slow_prior_loss
            if self.cfg.use_world_model
            else jnp.zeros((), dtype=jnp.float32)
        )

        improvement_loss = jnp.zeros((), dtype=jnp.float32)
        loop_mono_gain = jnp.zeros((), dtype=jnp.float32)
        if n_loops > 1 and self.cfg.use_world_model and m_total > 1 and step1_per_loop:
            tgt1 = jax.lax.stop_gradient(manifold_tensor[:, 1:, :]).astype(jnp.float32)
            loop_mses = [jnp.mean(jnp.square(p[:, :-1, :].astype(jnp.float32) - tgt1)) for p in step1_per_loop]
            improvement_loss = loop_mses[-1] + jax.nn.relu(loop_mses[-1] - jax.lax.stop_gradient(loop_mses[0]))
            loop_mono_gain = loop_mses[0] - loop_mses[-1]

        total_loss = (
            ce_loss
            + self.cfg.world_loss_weight * world_loss
            + self.cfg.sigreg_loss_weight * sigreg_loss
            + self.cfg.improvement_loss_weight * improvement_loss
        )

        out.update({
            "loss": total_loss,
            "ce_loss": ce_loss,
            "sigreg_loss": sigreg_loss,
            "world_loss": world_loss,
            "improvement_loss": improvement_loss,
            "loop_monotonic_gain": loop_mono_gain,
            "mean_surprise": jnp.mean(surprise),
        })

        if return_diag_tensors:
            out["concepts_diag"] = _sample_diag_rows_jax(manifold_tensor, max_rows=512)
            if self.cfg.sigreg_on_world_lane:
                out["aux_concepts_diag"] = _sample_diag_rows_jax(concepts, max_rows=512)
            if self.cfg.use_world_model and world_preds:
                out.update(self._compute_world_r2(world_preds, manifold_tensor))
                if m_total > 1:
                    ct = jax.lax.stop_gradient(concepts[:, 1:, :]).astype(jnp.float32).reshape(-1, self.cfg.d_model)
                    cp = jax.lax.stop_gradient(c_hat_slow[:, 1:, :]).astype(jnp.float32).reshape(-1, self.cfg.d_model)
                    sp_var = jnp.maximum(jnp.mean(jnp.square(ct - jnp.mean(ct, axis=0, keepdims=True))), 1e-8)
                    out["slow_prior_r2"] = 1.0 - jnp.mean(jnp.square(cp - ct)) / sp_var
        return out

    def apply_primal_dual(self, core_stats) -> None:
        moe_cnt, moe_tot, fast_cnt, fast_tot, depth_act, depth_val = core_stats
        for li, layer in enumerate(self.core_layers):
            layer.moe.apply_primal_dual(moe_cnt[li], moe_tot[li])
        self.depth_router.apply_primal_dual(depth_act, depth_val)
        if self.fast_pool is not None:
            has_data = fast_tot > 0.0
            lf = fast_cnt / jnp.maximum(fast_tot, 1.0)
            target = 1.0 / float(self.fast_pool.n_experts)
            delta = self.fast_pool.bias_lr * jnp.sign(target - lf) * has_data.astype(jnp.float32)
            nb = self.fast_pool.expert_bias[...] + delta
            self.fast_pool.expert_bias[...] = nb - jnp.mean(nb)
            self.fast_pool.last_load_frac[...] = jnp.where(has_data, lf, self.fast_pool.last_load_frac[...])

    def buffer_metrics_host(self, eff_phase: Optional[int] = None) -> Dict[str, float]:
        cvs, dead = [], 0.0
        for layer in self.core_layers:
            cv, d = layer.moe.load_metrics_jax()
            cvs.append(float(cv))
            dead += float(d)
        stats: Dict[str, float] = {
            "moe_load_cv": sum(cvs) / max(len(cvs), 1),
            "moe_dead_experts": dead,
        }
        ph = self.cfg.phase if eff_phase is None else eff_phase
        if ph >= 2 and self.cfg.max_loops > 1:
            stats.update(self.depth_router.depth_metrics_dict())
        if self.fast_pool is not None and ph >= 3:
            lf = self.fast_pool.last_load_frac[...]
            stats["fast_load_cv"] = float(jnp.std(lf) / jnp.maximum(jnp.mean(lf), 1e-8))
        return stats


# ===========================================================================
# Fair Iso-Active-Param Baselines (`transformer_moe` & `kda_moe`)
# ===========================================================================

class BaselineBlock(nnx.Module):
    def __init__(self, cfg: BaselineJaxConfig, use_kda: bool, *, rngs: nnx.Rngs) -> None:
        self.use_kda = use_kda
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if use_kda:
            self.mixer = KDALinearAttention(cfg.d_model, n_heads=cfg.n_heads, chunk_size=cfg.kda_chunk_size, rngs=rngs)
        else:
            self.mixer = CausalGQAAttention(cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, rngs=rngs)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.moe = AuxLossFreeMoE(
            d_model=cfg.d_model,
            d_expert=cfg.moe_expert_dim,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=cfg.n_shared_experts,
            top_k=cfg.moe_top_k,
            bias_lr=cfg.moe_bias_lr,
            use_ragged_dot=cfg.use_ragged_dot,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, compute_dtype=None) -> Tuple[jax.Array, jax.Array, jax.Array]:
        dt = compute_dtype if compute_dtype is not None else x.dtype
        y, _ = self.mixer(self.norm1(x), compute_dtype=dt)
        x = x + y.astype(x.dtype)
        mo, mc, mt = self.moe(self.norm2(x), compute_dtype=dt)
        x = x + mo.astype(x.dtype)
        return x, mc, mt


class BaselineMoEJaxModel(nnx.Module):
    """Transformer+MoE or 3:1 KDA+MoE baseline using `jax.lax.ragged_dot` on all layers."""

    def __init__(self, cfg: BaselineJaxConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.compute_dtype = resolve_dtype(cfg.compute_dtype)
        self.tok_emb = nnx.Param(jax.random.normal(rngs.params(), (cfg.vocab_size, cfg.d_model), dtype=jnp.float32) * 0.02)
        self.blocks = _ModuleList([
            BaselineBlock(
                cfg,
                use_kda=(cfg.arch == "kda_moe" and ((i + 1) % (cfg.kda_hybrid_ratio + 1) != 0)),
                rngs=rngs,
            )
            for i in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        input_ids: jax.Array,
        targets: Optional[jax.Array] = None,
        *,
        training: bool = False,
        need_logits: bool = True,
        return_diag_tensors: bool = False,
        phase_override: Optional[int] = None,
        rng_key: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        dt = self.compute_dtype
        h = self.tok_emb[...][input_ids].astype(dt)
        mcs, mts = [], []
        for blk in self.blocks:
            h, mc, mt = blk(h, compute_dtype=dt)
            mcs.append(mc)
            mts.append(mt)
        h_final = self.final_norm(h)
        core_stats = (jnp.stack(mcs, axis=0), jnp.stack(mts, axis=0))

        out: Dict[str, Any] = {"core_stats": core_stats}
        if targets is None:
            out["logits"] = jax.lax.dot_general(
                h_final.astype(dt), self.tok_emb[...].astype(dt),
                (((h_final.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            return out

        if need_logits:
            logits = jax.lax.dot_general(
                h_final.astype(dt), self.tok_emb[...].astype(dt),
                (((h_final.ndim - 1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            t_flat = targets.reshape(-1)
            valid = (t_flat != -100).astype(jnp.float32)
            safe_t = jnp.where(t_flat != -100, t_flat, 0)
            lp = jax.nn.log_softmax(logits.reshape(-1, logits.shape[-1]), axis=-1)
            nll = -jnp.take_along_axis(lp, safe_t[:, None], axis=-1).squeeze(-1)
            ce_loss = jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1.0)
            out["logits"] = logits
        else:
            ce_loss = _chunked_lm_cross_entropy(
                h_final, self.tok_emb[...], targets, chunk_tokens=self.cfg.ce_chunk_tokens, compute_dtype=dt
            )
            out["logits"] = None

        out.update({"loss": ce_loss, "ce_loss": ce_loss})
        return out

    def apply_primal_dual(self, core_stats) -> None:
        moe_cnt, moe_tot = core_stats
        for li, blk in enumerate(self.blocks):
            blk.moe.apply_primal_dual(moe_cnt[li], moe_tot[li])

    def buffer_metrics_host(self, eff_phase: Optional[int] = None) -> Dict[str, float]:
        cvs, dead = [], 0.0
        for blk in self.blocks:
            cv, d = blk.moe.load_metrics_jax()
            cvs.append(float(cv))
            dead += float(d)
        return {"moe_load_cv": sum(cvs) / max(len(cvs), 1), "moe_dead_experts": dead}


def count_parameters_jax(model: nnx.Module) -> Dict[str, int]:
    """Count total, neural HBM, and active neural params (exact parity with PyTorch `count_parameters`)."""
    _, params, _ = nnx.split(model, nnx.Param, ...)
    total = sum(int(p.size) for p in jax.tree_util.tree_leaves(params))

    inactive = 0
    moe_list = []
    if isinstance(model, Continuum4JaxModel):
        moe_list = [layer.moe for layer in model.core_layers]
    elif isinstance(model, BaselineMoEJaxModel):
        moe_list = [blk.moe for blk in model.blocks]
    for m in moe_list:
        frac_inactive = max(0.0, 1.0 - (m.top_k / max(m.n_routed_experts, 1)))
        inactive += int(m.routed_param_count() * frac_inactive)

    return {
        "total_params": total,
        "neural_hbm_params": total,
        "engram_table_params": 0,
        "active_neural_params": total - inactive,
    }


def evaluate_test_a_verdict(
    baseline_val_ppl: float,
    c4_nosig_val_ppl: float,
    c4_sigreg_val_ppl: float,
    c4_sigreg_eff_rank_ratio: float,
) -> Dict[str, object]:
    """Same exact Test A kill criterion as PyTorch `diagnostics.py` (zero torch import)."""
    deg_nosig = 100.0 * (c4_sigreg_val_ppl - c4_nosig_val_ppl) / max(c4_nosig_val_ppl, 1e-6)
    deg_base = 100.0 * (c4_sigreg_val_ppl - baseline_val_ppl) / max(baseline_val_ppl, 1e-6)
    passed = (c4_sigreg_eff_rank_ratio >= 0.40) and (deg_nosig <= 3.0)
    return {
        "test": "Test_A_SIGReg_vs_CE",
        "passed": passed,
        "degradation_vs_nosig_pct": round(deg_nosig, 3),
        "degradation_vs_baseline_pct": round(deg_base, 3),
        "eff_rank_ratio": round(c4_sigreg_eff_rank_ratio, 4),
        "verdict": (
            "PASS: Collapse-free SIGReg world manifold coexists cleanly with Tier 0 CE."
            if passed
            else "FAIL: CE/SIGReg interference >3% or effective_rank_ratio < 0.40."
        ),
    }
