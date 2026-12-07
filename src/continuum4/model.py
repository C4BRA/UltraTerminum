"""Full Continuum-4 (C4) Four-Pillar Architecture + Iso-FLOP Baselines.

Contains:
    - CausalRoPEAttention: Clean RoPE GQA attention supporting both standard causal
      self-attention, local sliding-window attention (SWA), and MoR KV-sharing
      cross-attention for Loops 2..K.
    - Continuum4Model: Complete 4-pillar architecture implementing Progressive
      Awakening Phases 1, 2, 3, and 4.
    - BaselineMoEModel: Fair iso-FLOP / iso-active-param comparators:
        * "transformer_moe": Standard RoPE GQA + Aux-Loss-Free MoE
        * "kda_moe": 3:1 KDA + Full Attention + Aux-Loss-Free MoE (2-pillar hybrid)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from continuum4.chunking import DynamicConceptChunker
from continuum4.config import BaselineConfig, C4Config
from continuum4.memory import EngramMemory, KDALinearAttention, ULaCETMemoryPool, ULaCETState
from continuum4.mhc import IterAdaLN, MHCStreamMixer, RMSNorm
from continuum4.routing import AuxLossFreeMoE, CausalBucketedDepthRouter, SwiGLUExpert
from continuum4.sigreg import SIGRegLoss, compute_collapse_diagnostics


# ===========================================================================
# Rotary Positional Embeddings + Causal GQA / SWA / KV-Shared Attention
# ===========================================================================

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to x of shape (B, H, T, D_head)."""
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rotated * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 8192, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def get(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2] or self.cos_cached.device != device:
            self.inv_freq = self.inv_freq.to(device)
            self._build_cache(max(seq_len, self.cos_cached.shape[2]))
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


class CausalGQAAttention(nn.Module):
    """Causal GQA with optional sliding-window mask and MoR shared-KV support."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        window_size: Optional[int] = None,
        max_len: int = 4096,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        assert d_model % n_heads == 0 and n_heads % self.n_kv_heads == 0
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.rope = RotaryEmbedding(self.d_head, max_len=max_len)

    def forward(
        self,
        x: torch.Tensor,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        key_valid_mask: Optional[torch.Tensor] = None,
        query_active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        When `shared_kv` is supplied (MoR KV-sharing on Loops 2..K), queries from active
        hard concepts attend strictly causally over the full Loop-1 KV cache so easy
        early-exiting concepts never leave context holes!
        """
        b, t, _ = x.shape
        cos, sin = self.rope.get(t, x.device, x.dtype)

        q = self.q_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)

        if shared_kv is not None:
            k, v = shared_kv
        else:
            k = self.k_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)
            k = _apply_rope(k, cos, sin)
            shared_kv = (k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        # Build strictly causal mask (plus optional sliding window & key valid mask)
        needs_custom_mask = (self.window_size is not None) or (key_valid_mask is not None)
        if not needs_custom_mask:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        else:
            row = torch.arange(t, device=x.device).unsqueeze(1)
            col = torch.arange(t, device=x.device).unsqueeze(0)
            allowed = col <= row
            if self.window_size is not None:
                allowed = allowed & ((row - col) < self.window_size)
            attn_mask = allowed.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
            if key_valid_mask is not None:
                # Never mask out self-diagonal to avoid NaN softmax on padded rows
                kv_ok = key_valid_mask.bool().view(b, 1, 1, t)
                diag = torch.eye(t, device=x.device, dtype=torch.bool).view(1, 1, t, t)
                attn_mask = (attn_mask & kv_ok) | diag
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask)

        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        out = self.o_proj(out)
        if query_active_mask is not None:
            out = out * query_active_mask.unsqueeze(-1).to(out.dtype)
        return out, shared_kv


# ===========================================================================
# Tier 0 Peripheral Block (3:1 KDA + SWA, Uniform & Fast)
# ===========================================================================

class PeripheralBlock(nn.Module):
    """Uniform, non-branching Tier 0 token block (KDA linear attention or local SWA)."""

    def __init__(
        self,
        d_tok: int,
        n_heads: int,
        use_swa: bool = False,
        swa_window: int = 128,
        kda_chunk_size: int = 64,
        max_len: int = 2048,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.use_swa = use_swa
        self.norm1 = RMSNorm(d_tok, eps=eps)
        if use_swa:
            self.mixer = CausalGQAAttention(
                d_tok, n_heads=n_heads, n_kv_heads=n_heads, window_size=swa_window, max_len=max_len
            )
        else:
            self.mixer = KDALinearAttention(d_tok, n_heads=n_heads, chunk_size=kda_chunk_size)
        self.norm2 = RMSNorm(d_tok, eps=eps)
        self.ffn = SwiGLUExpert(d_tok, int(d_tok * 2.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.use_swa:
            y, _ = self.mixer(h)
        else:
            y, _ = self.mixer(h)
        x = x + y
        x = x + self.ffn(self.norm2(x))
        return x


# ===========================================================================
# Tier 1 Cognitive Core Block (4-Lane mHC + IterAdaLN + Aux-Loss-Free MoE + uLaCET)
# ===========================================================================

class CoreMHCLayer(nn.Module):
    """One shared layer of the 4-Lane mHC Looped Cognitive Core."""

    def __init__(self, cfg: C4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_mhc = cfg.use_mhc
        self.n_lanes = cfg.n_lanes if cfg.use_mhc else 1

        # Sub-block 1: Causal Attention with MoR KV-sharing
        self.attn_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps)
        self.attn = CausalGQAAttention(
            cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, max_len=cfg.max_seq_len
        )
        self.mhc_attn = (
            MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride)
            if cfg.use_mhc
            else None
        )

        # Sub-block 2: Globally shared uLaCET-MoE fast-weight memory interface
        self.mem_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps)
        self.mhc_mem = (
            MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride)
            if cfg.use_mhc
            else None
        )

        # Sub-block 3: Aux-Loss-Free Slow Reasoning MoE
        self.moe_adaln = IterAdaLN(cfg.d_model, cfg.max_loops, eps=cfg.rms_norm_eps)
        self.moe = AuxLossFreeMoE(
            d_model=cfg.d_model,
            d_expert=cfg.moe_expert_dim,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=cfg.n_shared_experts,
            top_k=cfg.moe_top_k,
            bias_lr=cfg.moe_bias_lr,
        )
        self.mhc_moe = (
            MHCStreamMixer(cfg.d_model, cfg.n_lanes, cfg.sinkhorn_iters, cfg.slow_lane_stride)
            if cfg.use_mhc
            else None
        )

    def _apply_subblock(
        self,
        lanes: torch.Tensor,
        mixer: Optional[MHCStreamMixer],
        adaln: IterAdaLN,
        loop_idx: int,
        active_mask: Optional[torch.Tensor],
        fn,
    ) -> torch.Tensor:
        if mixer is not None:
            h_pre, h_post, h_res = mixer.compute_maps(lanes, loop_idx=loop_idx)
            x_in = mixer.read(lanes, h_pre)
            x_norm, gate = adaln(x_in, loop_idx)
            delta = fn(x_norm)
            updated = mixer.write(lanes, delta, h_post, h_res, gate=gate)
            if active_mask is None:
                return updated
            # Inactive concepts preserve their exact prior lane state (zero drift!)
            return torch.where(active_mask.unsqueeze(-1).unsqueeze(-1), updated, lanes)
        else:
            x_in = lanes.squeeze(-2)
            x_norm, gate = adaln(x_in, loop_idx)
            delta = fn(x_norm) * gate
            updated = (x_in + delta).unsqueeze(-2)
            if active_mask is None:
                return updated
            return torch.where(active_mask.unsqueeze(-1).unsqueeze(-1), updated, lanes)

    def forward(
        self,
        lanes: torch.Tensor,
        loop_idx: int,
        valid_mask: Optional[torch.Tensor],
        active_mask: Optional[torch.Tensor],
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        fast_pool: Optional[ULaCETMemoryPool],
        fast_state: Optional[ULaCETState],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 1. Causal attention (populates KV on loop 0; reuses shared KV on loops 1..K-1)
        kv_box: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [shared_kv]

        def run_attn(x_norm: torch.Tensor) -> torch.Tensor:
            out, kv = self.attn(
                x_norm,
                shared_kv=kv_box[0],
                key_valid_mask=valid_mask,
                query_active_mask=active_mask,
            )
            kv_box[0] = kv
            return out

        lanes = self._apply_subblock(lanes, self.mhc_attn, self.attn_adaln, loop_idx, active_mask, run_attn)

        # 2. Globally shared uLaCET-MoE read (Pillar 1 + Pillar 4) when Phase >= 3
        if fast_pool is not None and fast_state is not None:
            def run_mem(x_norm: torch.Tensor) -> torch.Tensor:
                return fast_pool.read(x_norm, fast_state, valid_mask=active_mask)

            lanes = self._apply_subblock(lanes, self.mhc_mem, self.mem_adaln, loop_idx, active_mask, run_mem)

        # 3. Aux-Loss-Free Slow Reasoning MoE (Pillar 4)
        def run_moe(x_norm: torch.Tensor) -> torch.Tensor:
            return self.moe(x_norm, active_mask=active_mask)

        lanes = self._apply_subblock(lanes, self.mhc_moe, self.moe_adaln, loop_idx, active_mask, run_moe)
        assert kv_box[0] is not None
        return lanes, kv_box[0]


# ===========================================================================
# Multi-Horizon Fast LeWorldModel Predictor Head (Pillar 3)
# ===========================================================================

class MultiHorizonWorldHead(nn.Module):
    """Parallel multi-horizon latent concept predictor (Fast LeWorldModel style)."""

    def __init__(self, d_model: int, horizons: Tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.horizons = horizons
        self.norm = RMSNorm(d_model)
        # Parallel prefix heads predicting c_{tau + delta} simultaneously from world lane
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model, bias=False),
                )
                for _ in horizons
            ]
        )

    def forward(self, z_world: torch.Tensor) -> List[torch.Tensor]:
        h = self.norm(z_world)
        return [head(h) for head in self.heads]


# ===========================================================================
# Complete Continuum-4 (C4) Model
# ===========================================================================

def _chunked_lm_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Exact cross-entropy without materializing a massive (B*T, vocab) float32 logits tensor."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    if n_tok <= chunk_tokens:
        logits = F.linear(h_flat, weight)
        return F.cross_entropy(logits, t_flat, ignore_index=-100)

    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    valid_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        tc = t_flat[start:end]
        lc = F.linear(h_flat[start:end], weight)
        loss_sum = loss_sum + F.cross_entropy(lc, tc, ignore_index=-100, reduction="sum").float()
        valid_sum = valid_sum + (tc != -100).float().sum()
    return loss_sum / valid_sum.clamp_min(1.0)


@dataclass
class C4Output:
    logits: Optional[torch.Tensor]
    loss: Optional[torch.Tensor] = None
    ce_loss: Optional[torch.Tensor] = None
    world_loss: Optional[torch.Tensor] = None
    sigreg_loss: Optional[torch.Tensor] = None
    improvement_loss: Optional[torch.Tensor] = None
    ratio_loss: Optional[torch.Tensor] = None
    fast_state: Optional[ULaCETState] = None
    concepts_for_diag: Optional[torch.Tensor] = None
    aux_concepts_for_diag: Optional[torch.Tensor] = None  # Raw concepts when sigreg_on_world_lane=True
    metrics: Dict[str, float] = field(default_factory=dict)


def _sample_diag_rows(t: torch.Tensor, mask: Optional[torch.Tensor], max_rows: int = 512) -> torch.Tensor:
    """Compact strided subsample for pooled eval diagnostics (avoids 256MB D2H copies on unchunked B=32)."""
    flat = t.detach().reshape(-1, t.shape[-1])
    if mask is not None:
        flat = flat[mask.bool().reshape(-1)]
    if flat.shape[0] > max_rows:
        stride = max(flat.shape[0] // max_rows, 1)
        flat = flat[::stride][:max_rows]
    return flat.cpu()


class Continuum4Model(nn.Module):
    """Continuum-4 (C4): Four-Pillar Manifold-Anchored Predictive Concept Architecture."""

    def __init__(self, cfg: C4Config) -> None:
        super().__init__()
        self.cfg = cfg

        # --- Tier 0: Uniform Peripheral Codec ---
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_tok)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.engram = (
            EngramMemory(
                d_tok=cfg.d_tok,
                table_size=cfg.engram_table_size,
                d_emb=cfg.engram_d_emb,
                n_heads=cfg.engram_n_heads,
            )
            if cfg.use_engram
            else None
        )

        # 3:1 KDA + Local SWA peripheral encoder & decoder
        self.enc_blocks = nn.ModuleList(
            [
                PeripheralBlock(
                    d_tok=cfg.d_tok,
                    n_heads=cfg.codec_n_heads,
                    use_swa=(cfg.codec_all_attn or (i == cfg.n_codec_enc_layers - 1 and cfg.n_codec_enc_layers >= 2)),
                    swa_window=cfg.codec_swa_window,
                    kda_chunk_size=cfg.kda_chunk_size,
                    max_len=cfg.max_seq_len,
                    eps=cfg.rms_norm_eps,
                )
                for i in range(cfg.n_codec_enc_layers)
            ]
        )

        self.chunker = DynamicConceptChunker(
            d_tok=cfg.d_tok,
            d_model=cfg.d_model,
            target_ratio=cfg.target_compression_ratio,
            enabled=cfg.use_dynamic_chunking,
            mode=cfg.chunking_mode,
        )

        # Optional residual adapter if detaching CE gradients at concept boundary (Test A pivot arm)
        self.ce_adapter = (
            nn.Linear(cfg.d_model, cfg.d_model, bias=False) if cfg.detach_ce_at_concept else None
        )

        # --- Pillar 3: Collapse-Free SIGReg Manifold + Slow Prior + Multi-Horizon World Head ---
        self.sigreg = SIGRegLoss(num_slices=cfg.sigreg_num_slices, num_knots=cfg.sigreg_num_knots)
        # Lightweight causal slow prior predictor producing c_hat_slow_t from c_{t-1}
        # so Predictive Gap e_t = c_t - c_hat_slow_t is available strictly causally BEFORE looping!
        self.slow_prior = nn.Sequential(
            RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.world_head = MultiHorizonWorldHead(cfg.d_model, horizons=cfg.world_horizons)

        # --- Tier 1: 4-Lane mHC Looped Cognitive Core ---
        self.n_lanes = cfg.n_lanes if cfg.use_mhc else 1
        self.lane_init_proj = nn.Linear(cfg.d_model, self.n_lanes * cfg.d_model, bias=False)
        self.core_layers = nn.ModuleList([CoreMHCLayer(cfg) for _ in range(cfg.n_core_layers)])
        self.lane_readout = nn.Linear(self.n_lanes * cfg.d_model, cfg.d_model, bias=False)
        self.core_out_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        # --- Pillar 4: Causal Bucketed Depth Router ---
        self.depth_router = CausalBucketedDepthRouter(
            d_model=cfg.d_model,
            max_loops=cfg.max_loops,
            target_fracs=cfg.loop_target_fracs,
            mode=cfg.depth_routing_mode,
            delta_weight=cfg.depth_priority_delta_weight,
            bias_lr=cfg.depth_bias_lr,
        )

        # --- Pillar 1: Globally Shared uLaCET-MoE Fast-Weight Pool ---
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
            )
            if cfg.use_ulacet_memory
            else None
        )

        # --- Tier 0 Decoder & LM Head ---
        self.dec_blocks = nn.ModuleList(
            [
                PeripheralBlock(
                    d_tok=cfg.d_tok,
                    n_heads=cfg.codec_n_heads,
                    use_swa=(cfg.codec_all_attn or (i == 0 and cfg.n_codec_dec_layers >= 2)),
                    swa_window=cfg.codec_swa_window,
                    kda_chunk_size=cfg.kda_chunk_size,
                    max_len=cfg.max_seq_len,
                    eps=cfg.rms_norm_eps,
                )
                for i in range(cfg.n_codec_dec_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_tok, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_tok, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

    def _compute_world_loss(
        self,
        preds: List[torch.Tensor],
        targets: torch.Tensor,
        concept_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-horizon MSE loss predicting c_{tau + delta} from world lane at tau."""
        m = targets.shape[1]
        total = targets.new_zeros(())
        weight_sum = 0.0
        for delta, w, pred in zip(self.cfg.world_horizons, self.cfg.world_horizon_weights, preds):
            if m <= delta:
                continue
            p_slice = pred[:, :-delta, :]
            t_slice = targets[:, delta:, :].detach() if self.cfg.world_detach_target else targets[:, delta:, :]
            valid_f = (concept_mask[:, :-delta] & concept_mask[:, delta:]).float()
            mse = (p_slice - t_slice).float().square().mean(dim=-1)
            loss_d = (mse * valid_f).sum() / valid_f.sum().clamp_min(1.0)
            total = total + w * loss_d
            weight_sum += w
        return total / max(weight_sum, 1.0)

    @torch.no_grad()
    def _compute_world_r2(
        self,
        preds: List[torch.Tensor],
        targets: torch.Tensor,
        concept_mask: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        """Compute normalized variance explained R^2 = 1 - MSE / Var(target) per horizon (eval only)."""
        if not preds:
            return {}
        m = targets.shape[1]
        r2s: List[float] = []
        out: Dict[str, float] = {}
        for delta, pred in zip(self.cfg.world_horizons, preds):
            if m <= delta:
                continue
            p_s = pred[:, :-delta, :].detach().float()
            t_s = targets[:, delta:, :].detach().float()
            if concept_mask is not None:
                valid = (concept_mask[:, :-delta] & concept_mask[:, delta:]).bool()
                p_v = p_s[valid]
                t_v = t_s[valid]
            else:
                p_v = p_s.reshape(-1, p_s.shape[-1])
                t_v = t_s.reshape(-1, t_s.shape[-1])
            if t_v.shape[0] < 4:
                continue
            mse = (p_v - t_v).square().mean()
            var = (t_v - t_v.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            r2 = float((1.0 - mse / var).item())
            if delta == self.cfg.world_horizons[0]:
                out[f"world_r2_h{delta}"] = r2
            r2s.append(r2)
        if r2s:
            out["world_r2_mean"] = sum(r2s) / len(r2s)
        return out

    def _run_core_chunk(
        self,
        concepts: torch.Tensor,
        concept_mask: torch.Tensor,
        surprise: torch.Tensor,
        fast_state: Optional[ULaCETState],
        n_loops: int,
        unbounded_threshold: Optional[float] = None,
        all_valid: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run 4-Lane mHC Looped Cognitive Core over a concept chunk (B, M, D).

        When `all_valid=True` (chunking_mode in {'none', 'fixed_stride'}), omits `key_valid_mask`
        so PyTorch SDPA activates FlashAttention-2 `is_causal=True` instead of materializing a
        dense (B, 1, T, T) boolean mask.
        """
        b, m, d = concepts.shape
        lanes = self.lane_init_proj(concepts).view(b, m, self.n_lanes, d)
        lanes = lanes.clone()
        lanes[:, :, 0, :] = lanes[:, :, 0, :] + concepts

        fast_pool = self.fast_pool if self.cfg.ulacet_enabled_for_phase() else None
        shared_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.core_layers)

        active_mask = concept_mask.bool()
        state_delta = torch.zeros_like(surprise)
        loop_world_preds: List[List[torch.Tensor]] = []
        world_lane_idx = 1 if self.n_lanes >= 2 else 0
        mem_lane_idx = 2 if self.n_lanes >= 3 else 0
        run_world_head = self.cfg.use_world_model
        kv_valid_arg = None if all_valid else concept_mask

        for k in range(n_loops):
            if k > 0:
                lane_summary = lanes.mean(dim=-2)
                priority = self.depth_router.compute_priority(surprise, state_delta, lane_summary)
                active_mask, _ = self.depth_router.select_active_mask(
                    loop_idx=k,
                    priority=priority,
                    prev_active_mask=active_mask,
                    valid_mask=concept_mask,
                    unbounded_threshold=unbounded_threshold,
                )

                # TRM-style selective detach: detach ONLY concepts entering loop k so every
                # concept backpropagates cleanly through its OWN final active refinement loop.
                if self.cfg.trm_detached_loops and self.training:
                    if all_valid and self.cfg.depth_routing_mode == "uniform":
                        lanes = lanes.detach()
                    else:
                        lanes = torch.where(active_mask.unsqueeze(-1).unsqueeze(-1), lanes.detach(), lanes)
                    shared_kvs = [
                        (kv[0].detach(), kv[1].detach()) if kv is not None else None for kv in shared_kvs
                    ]

            is_full_active = all_valid and (k == 0 or self.cfg.depth_routing_mode == "uniform")
            layer_active_arg = None if is_full_active else active_mask

            prev_lanes = lanes
            for layer_idx, layer in enumerate(self.core_layers):
                lanes, kv = layer(
                    lanes=lanes,
                    loop_idx=k,
                    valid_mask=kv_valid_arg,
                    active_mask=layer_active_arg,
                    shared_kv=shared_kvs[layer_idx],
                    fast_pool=fast_pool,
                    fast_state=fast_state,
                )
                if k == 0:
                    shared_kvs[layer_idx] = kv

            # Strictly causal per-concept relative state delta (prevents Loop 0 threshold inversion!)
            if k + 1 < n_loops:
                prev_norm = prev_lanes.detach().float().norm(dim=(-2, -1)).clamp_min(1e-4)
                state_delta = (lanes - prev_lanes).detach().float().norm(dim=(-2, -1)) / prev_norm

            if run_world_head:
                z_world = lanes[:, :, world_lane_idx, :]
                loop_world_preds.append(self.world_head(z_world))

        refined = self.core_out_norm(self.lane_readout(lanes.reshape(b, m, self.n_lanes * d)))
        z_world_final = lanes[:, :, world_lane_idx, :]
        z_mem_final = lanes[:, :, mem_lane_idx, :]
        final_preds = loop_world_preds[-1] if loop_world_preds else []
        step1_preds_per_loop = [lp[0] for lp in loop_world_preds] if loop_world_preds else []
        return refined, final_preds, step1_preds_per_loop, z_world_final, z_mem_final

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        fast_state: Optional[ULaCETState] = None,
        return_diagnostics: bool = False,
        return_concepts_only: bool = False,
        need_logits: bool = True,
        unbounded_threshold: Optional[float] = None,
    ) -> C4Output:
        b, t = input_ids.shape
        device = input_ids.device

        # ------------------------------------------------------------------
        # Tier 0 Encoder: Embedding + Engram O(1) Lookup + 3:1 KDA/SWA
        # ------------------------------------------------------------------
        h = self.tok_emb(input_ids)
        if self.engram is not None:
            h = self.engram(input_ids, h)
        for blk in self.enc_blocks:
            h = blk(h)

        # Strictly causal dynamic concept chunking
        packet = self.chunker.chunk(h)
        concepts = packet.concepts          # (B, M, D_model)
        c_mask = packet.concept_mask        # (B, M)
        m_total = concepts.shape[1]

        # ------------------------------------------------------------------
        # Unified Predictive Gap e_t = c_t - c_hat_slow_t (strictly causal!)
        # ------------------------------------------------------------------
        # Predict c_t from c_{t-1} via slow prior (shifted right by 1, zero for tau=0)
        c_prev = F.pad(concepts[:, :-1, :], (0, 0, 1, 0))
        c_hat_slow = self.slow_prior(c_prev)
        c_hat_slow[:, 0, :] = 0.0
        predictive_gap = concepts - c_hat_slow  # (B, M, D_model)
        surprise = predictive_gap.detach().float().norm(dim=-1) / (self.cfg.d_model ** 0.5)  # (B, M)

        # Slow-prior next-concept prediction loss (no .any() host sync!)
        slow_prior_loss = concepts.new_zeros(())
        if m_total > 1:
            sp_valid = c_mask[:, 1:].float()
            sp_mse = (c_hat_slow[:, 1:, :] - concepts[:, 1:, :].detach()).float().square().mean(dim=-1)
            slow_prior_loss = (sp_mse * sp_valid).sum() / sp_valid.sum().clamp_min(1.0)

        # ------------------------------------------------------------------
        # Tier 1 Cognitive Core (chunked along concept axis for uLaCET-MoE!)
        # ------------------------------------------------------------------
        n_loops = self.cfg.active_loops_for_phase()
        use_ulacet = self.cfg.ulacet_enabled_for_phase() and (self.fast_pool is not None)
        all_valid = self.chunker.mode != "hnet"

        if use_ulacet or self.cfg.chunk_core_always:
            if use_ulacet and fast_state is None:
                fast_state = self.fast_pool.init_state(b, device=device, dtype=concepts.dtype)
            chunk_c = max(self.cfg.fast_chunk_concepts, 1)
            refined_chunks: List[torch.Tensor] = []
            z_world_chunks: List[torch.Tensor] = []
            pred_chunks: List[List[torch.Tensor]] = [[] for _ in self.cfg.world_horizons]
            loop_step1_chunks: List[List[torch.Tensor]] = [[] for _ in range(n_loops)]
            ulacet_diag: Dict[str, float] = {}

            for start in range(0, m_total, chunk_c):
                end = min(start + chunk_c, m_total)
                c_sub = concepts[:, start:end, :]
                m_sub = c_mask[:, start:end]
                s_sub = surprise[:, start:end]
                e_sub = predictive_gap[:, start:end, :]

                # 1. Read strictly from fast_state built ONLY from previous chunks (< start)
                ref_sub, preds_sub, step1_sub, zw_sub, zm_sub = self._run_core_chunk(
                    c_sub,
                    m_sub,
                    s_sub,
                    fast_state if use_ulacet else None,
                    n_loops,
                    unbounded_threshold=unbounded_threshold,
                    all_valid=all_valid,
                )
                refined_chunks.append(ref_sub)
                z_world_chunks.append(zw_sub)
                for hi, p_h in enumerate(preds_sub):
                    pred_chunks[hi].append(p_h)
                for li, p_l in enumerate(step1_sub):
                    loop_step1_chunks[li].append(p_l)

                # 2. Chunk-boundary Muon-orthogonalized Elastic update!
                if use_ulacet:
                    # Deep cross-depth uTTT write (arXiv:2610.05484): blend deep Lane 2 state into keys/values
                    if self.cfg.fast_deep_write:
                        write_keys = c_sub + 0.5 * zm_sub
                        write_targets = (e_sub + 0.5 * (zm_sub - c_hat_slow[:, start:end, :])) if self.cfg.fast_write_surprise_only else (c_sub + 0.5 * zm_sub)
                    else:
                        write_keys = c_sub
                        write_targets = e_sub if self.cfg.fast_write_surprise_only else c_sub
                    s_gate = 2.0 * torch.sigmoid((s_sub - 0.75) * 2.0) if self.cfg.fast_write_surprise_only else torch.ones_like(s_sub)
                    fast_state, ulacet_diag = self.fast_pool.update_chunk(
                        keys_x=write_keys,
                        gap_targets=write_targets,
                        surprise_weights=s_gate,
                        state=fast_state,
                        valid_mask=None if all_valid else m_sub,
                        return_diagnostics=return_diagnostics,
                    )

            refined_concepts = torch.cat(refined_chunks, dim=1)
            z_world_all = torch.cat(z_world_chunks, dim=1)
            world_preds = [torch.cat(pc, dim=1) for pc in pred_chunks] if self.cfg.use_world_model else []
            step1_per_loop = [torch.cat(lc, dim=1) for lc in loop_step1_chunks] if self.cfg.use_world_model else []
        else:
            ulacet_diag = {}
            refined_concepts, world_preds, step1_per_loop, z_world_all, _ = self._run_core_chunk(
                concepts, c_mask, surprise, None, n_loops, unbounded_threshold=unbounded_threshold, all_valid=all_valid
            )

        # ------------------------------------------------------------------
        # Tier 0 Decoder: Causal De-Chunking + Local Decoder + LM Head
        # ------------------------------------------------------------------
        core_for_dec = (
            self.ce_adapter(refined_concepts.detach()) + refined_concepts.detach()
            if self.ce_adapter is not None
            else refined_concepts
        )
        h_dec = self.chunker.dechunk(core_for_dec, packet, h)
        for blk in self.dec_blocks:
            h_dec = blk(h_dec)
        h_final = self.final_norm(h_dec)

        # ------------------------------------------------------------------
        # Losses & Telemetry (ZERO .item() host syncs unless return_diagnostics!)
        # ------------------------------------------------------------------
        metrics: Dict[str, float] = {}
        if return_diagnostics:
            metrics["compression_ratio"] = float(packet.compression_ratio.item())
            metrics["mean_surprise"] = float(
                ((surprise * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)).item()
            )
            metrics.update(ulacet_diag)

        if targets is None:
            logits = self.lm_head(h_final)
            return C4Output(logits=logits, fast_state=fast_state, metrics=metrics)

        if need_logits:
            logits = self.lm_head(h_final)
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        else:
            logits = None
            ce_loss = _chunked_lm_cross_entropy(h_final, self.lm_head.weight, targets)

        # Pillar 3: Collapse-Free SIGReg + Multi-Horizon World Prediction
        # When sigreg_on_world_lane=True (mHC Lane-Split!), anchor Lane 1 (z_world) without over-whitening Lane 0/c_t!
        # Pass mask=None when all_valid to skip CUDA's hidden bool-index nonzero host sync!
        manifold_tensor = z_world_all if self.cfg.sigreg_on_world_lane else concepts
        sig_mask = None if all_valid else c_mask
        sigreg_loss = (
            self.sigreg(manifold_tensor, mask=sig_mask) if self.cfg.use_sigreg else ce_loss.new_zeros(())
        )
        world_loss = (
            self._compute_world_loss(world_preds, manifold_tensor, c_mask) + 0.5 * slow_prior_loss
            if self.cfg.use_world_model
            else ce_loss.new_zeros(())
        )

        # Pillar 2: TRM Deep Improvement Supervision across loops (no .any() host sync!)
        improvement_loss = ce_loss.new_zeros(())
        if n_loops > 1 and self.cfg.use_world_model and m_total > 1:
            valid_1 = (c_mask[:, :-1] & c_mask[:, 1:]).float()
            denom_1 = valid_1.sum().clamp_min(1.0)
            loop_mses = []
            for li, pred_1 in enumerate(step1_per_loop):
                mse_l = (pred_1[:, :-1, :] - manifold_tensor[:, 1:, :].detach()).float().square().mean(dim=-1)
                mse_mean = (mse_l * valid_1).sum() / denom_1
                loop_mses.append(mse_mean)
                if return_diagnostics:
                    metrics[f"loop{li}_world_mse"] = float(mse_mean.item())
            improvement_loss = loop_mses[-1] + F.relu(loop_mses[-1] - loop_mses[0].detach())
            if return_diagnostics:
                metrics["loop_monotonic_gain"] = float((loop_mses[0] - loop_mses[-1]).item())

        ratio_loss = packet.ratio_loss if self.chunker.mode == "hnet" else ce_loss.new_zeros(())

        total_loss = (
            ce_loss
            + self.cfg.world_loss_weight * world_loss
            + self.cfg.sigreg_loss_weight * sigreg_loss
            + self.cfg.improvement_loss_weight * improvement_loss
            + self.cfg.chunk_ratio_loss_weight * ratio_loss
        )

        concepts_for_diag = None
        aux_concepts_for_diag = None
        if return_diagnostics or return_concepts_only:
            if self.cfg.use_world_model and world_preds:
                metrics.update(self._compute_world_r2(world_preds, manifold_tensor, sig_mask))
                if m_total > 1:
                    with torch.no_grad():
                        c_tgt = concepts[:, 1:, :].detach().float()
                        c_prd = c_hat_slow[:, 1:, :].detach().float()
                        if not all_valid:
                            vm = c_mask[:, 1:].bool()
                            c_tgt, c_prd = c_tgt[vm], c_prd[vm]
                        else:
                            c_tgt = c_tgt.reshape(-1, c_tgt.shape[-1])
                            c_prd = c_prd.reshape(-1, c_prd.shape[-1])
                        if c_tgt.shape[0] >= 4:
                            sp_var = (c_tgt - c_tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                            metrics["slow_prior_r2"] = float((1.0 - (c_prd - c_tgt).square().mean() / sp_var).item())
            concepts_for_diag = _sample_diag_rows(manifold_tensor, sig_mask, max_rows=512)
            if self.cfg.sigreg_on_world_lane:
                aux_concepts_for_diag = _sample_diag_rows(concepts, sig_mask, max_rows=512)
            if fast_state is not None:
                metrics["fast_state_mb_per_seq"] = fast_state.bytes_per_sequence() / (1024.0 * 1024.0)

        if return_diagnostics:
            metrics.update(compute_collapse_diagnostics(manifold_tensor, mask=sig_mask))
        elif return_concepts_only:
            metrics["compression_ratio"] = float(packet.compression_ratio.item())
            metrics["mean_surprise"] = float(
                ((surprise * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)).item()
            )

        return C4Output(
            logits=logits,
            loss=total_loss,
            ce_loss=ce_loss,
            world_loss=world_loss,
            sigreg_loss=sigreg_loss,
            improvement_loss=improvement_loss,
            ratio_loss=ratio_loss,
            fast_state=fast_state,
            concepts_for_diag=concepts_for_diag,
            aux_concepts_for_diag=aux_concepts_for_diag,
            metrics=metrics,
        )

    @torch.no_grad()
    def post_optimizer_step(self, return_metrics: bool = False) -> Dict[str, float]:
        """Execute all out-of-graph primal-dual updates purely on-device (zero .item() unless logging!)."""
        stats: Dict[str, float] = {}
        cvs = []
        dead = 0.0
        for layer in self.core_layers:
            m = layer.moe.update_load_balance_biases(return_metrics=return_metrics)
            if return_metrics:
                cvs.append(m["load_cv"])
                dead += m["dead_experts"]
        if return_metrics and cvs:
            stats["moe_load_cv"] = sum(cvs) / len(cvs)
            stats["moe_dead_experts"] = dead

        if self.cfg.active_loops_for_phase() > 1:
            stats.update(self.depth_router.update_thresholds(return_metrics=return_metrics))

        if self.fast_pool is not None and self.cfg.ulacet_enabled_for_phase():
            stats.update(self.fast_pool.update_load_balance_biases(return_metrics=return_metrics))
        return stats


# ===========================================================================
# Fair Iso-FLOP / Iso-Active-Param Baselines (Transformer+MoE & KDA+MoE)
# ===========================================================================

class BaselineBlock(nn.Module):
    def __init__(self, cfg: BaselineConfig, use_kda: bool) -> None:
        super().__init__()
        self.use_kda = use_kda
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if use_kda:
            self.mixer = KDALinearAttention(cfg.d_model, n_heads=cfg.n_heads, chunk_size=cfg.kda_chunk_size)
        else:
            self.mixer = CausalGQAAttention(
                cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, max_len=cfg.max_seq_len
            )
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.moe = AuxLossFreeMoE(
            d_model=cfg.d_model,
            d_expert=cfg.moe_expert_dim,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=cfg.n_shared_experts,
            top_k=cfg.moe_top_k,
            bias_lr=cfg.moe_bias_lr,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.mixer(self.norm1(x))
        x = x + y
        x = x + self.moe(self.norm2(x))
        return x


class BaselineMoEModel(nn.Module):
    """Fair iso-FLOP baseline: either standard Transformer+MoE or 3:1 KDA+MoE (2-pillar)."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [
                BaselineBlock(
                    cfg,
                    use_kda=(
                        cfg.arch == "kda_moe" and ((i + 1) % (cfg.kda_hybrid_ratio + 1) != 0)
                    ),
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        need_logits: bool = True,
        **kwargs,
    ) -> C4Output:
        h = self.tok_emb(input_ids)
        for blk in self.blocks:
            h = blk(h)
        h_final = self.final_norm(h)
        if targets is None:
            return C4Output(logits=self.lm_head(h_final))
        if need_logits:
            logits = self.lm_head(h_final)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            return C4Output(logits=logits, loss=ce_loss, ce_loss=ce_loss)
        ce_loss = _chunked_lm_cross_entropy(h_final, self.lm_head.weight, targets)
        return C4Output(logits=None, loss=ce_loss, ce_loss=ce_loss)

    @torch.no_grad()
    def post_optimizer_step(self, return_metrics: bool = False) -> Dict[str, float]:
        cvs = []
        for blk in self.blocks:
            m = blk.moe.update_load_balance_biases(return_metrics=return_metrics)
            if return_metrics:
                cvs.append(m["load_cv"])
        return {"moe_load_cv": sum(cvs) / max(len(cvs), 1)} if return_metrics else {}
