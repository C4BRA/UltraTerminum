"""Configuration dataclasses and matched presets for Continuum-4 JAX/TPU (`C4v4`).

Includes:
    - Exact PyTorch-matched presets (`c4_jax_tiny`, `c4_jax_reasoning`, `c4_jax_micro_v4`,
      `baseline_jax_micro`) for strict continuity & weight-by-weight parity with `src/continuum4/`.
    - Trillium `v6e`-aligned presets (`c4_jax_v6e_micro`, `baseline_jax_v6e_micro`) whose
      hidden/expert/vocab dims are multiples of 256 to saturate v6e's two 256x256 MXUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import jax.numpy as jnp


def resolve_dtype(name: str):
    if name in ("bf16", "bfloat16"):
        return jnp.bfloat16
    if name in ("fp32", "float32"):
        return jnp.float32
    if name in ("fp16", "float16"):
        return jnp.float16
    raise ValueError(f"Unsupported dtype: {name}")


@dataclass
class C4JaxConfig:
    """Static-shape TPU-optimized configuration for pruned Continuum-4 (`C4v4`).

    NOTE: H-Net dynamic chunking and layer-0 Engram were killed on BPE by Exp 5 and are
    deliberately omitted here so every XLA tensor shape is 100% static (zero recompiles).
    Deterministic `fixed_stride` causal pooling is supported if compression is desired.
    """

    vocab_size: int = 50257
    max_seq_len: int = 2048
    pad_token_id: int = 50256
    compute_dtype: str = "bfloat16"  # "float32" for exact CPU parity tests

    # Progressive awakening phase & ablation switches
    phase: int = 1
    chunking_mode: Literal["none", "fixed_stride"] = "none"
    target_compression_ratio: float = 4.0
    use_sigreg: bool = True
    sigreg_on_world_lane: bool = False
    use_world_model: bool = True
    detach_ce_at_concept: bool = False
    use_mhc: bool = True
    use_ulacet_memory: bool = False
    fast_deep_write: bool = False
    chunk_core_always: bool = False
    depth_routing_mode: Literal["predictive_gap", "learned_mor", "uniform", "random"] = "predictive_gap"
    trm_detached_loops: bool = True

    # Tier 0: Uniform Peripheral Codec (KDA + local SWA)
    d_tok: int = 384
    n_codec_enc_layers: int = 2
    n_codec_dec_layers: int = 2
    codec_n_heads: int = 6
    codec_swa_window: int = 128
    codec_all_attn: bool = False
    kda_chunk_size: int = 32

    # Tier 1: 4-Lane mHC Looped Cognitive Core
    d_model: int = 512
    n_core_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 4
    n_lanes: int = 4
    slow_lane_stride: int = 2
    sinkhorn_iters: int = 12
    max_loops: int = 4
    loop_target_fracs: Tuple[float, ...] = (1.0, 0.50, 0.25, 0.125)
    depth_priority_delta_weight: float = 0.25
    depth_bias_lr: float = 0.02

    # Pillar 4: Aux-Loss-Free Slow Reasoning MoE (`jax.lax.ragged_dot`)
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dim: int = 768
    moe_bias_lr: float = 0.005
    use_ragged_dot: bool = True

    # Pillar 3: Collapse-Free Latent World Model (SIGReg + Weak-SIGReg)
    world_horizons: Tuple[int, ...] = (1, 2, 4)
    world_horizon_weights: Tuple[float, ...] = (1.0, 0.5, 0.25)
    world_loss_weight: float = 0.15
    sigreg_loss_weight: float = 0.03
    sigreg_num_slices: int = 256
    sigreg_num_knots: int = 32
    sigreg_max_ep_samples: int = 4096
    world_detach_target: bool = True
    improvement_loss_weight: float = 0.10

    # Pillar 1 (Stage 2): Globally Shared uLaCET-MoE Fast-Weight Pool
    n_fast_experts: int = 4
    fast_top_k: int = 2
    fast_rank: int = 48
    fast_chunk_concepts: int = 128
    fast_muon_steps: int = 5
    fast_init_lr: float = 0.08
    fast_elastic_weight: float = 0.05
    fast_fisher_ema: float = 0.90
    fast_anchor_ema: float = 0.90
    fast_write_surprise_only: bool = False  # FullTarget beat GAP 3/3 in Exp 3 v3!

    # General
    rms_norm_eps: float = 1e-6
    ce_chunk_tokens: int = 1024

    def active_loops_for_phase(self) -> int:
        return 1 if self.phase <= 1 else self.max_loops

    def ulacet_enabled_for_phase(self) -> bool:
        return self.use_ulacet_memory and self.phase >= 3


@dataclass
class BaselineJaxConfig:
    """Configuration for iso-active-param baselines (`transformer_moe` or `kda_moe`)."""

    arch: Literal["transformer_moe", "kda_moe"] = "transformer_moe"
    vocab_size: int = 50257
    max_seq_len: int = 2048
    compute_dtype: str = "bfloat16"
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 6
    n_kv_heads: int = 6
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dim: int = 640
    moe_bias_lr: float = 0.005
    use_ragged_dot: bool = True
    kda_chunk_size: int = 32
    kda_hybrid_ratio: int = 3
    rms_norm_eps: float = 1e-6
    ce_chunk_tokens: int = 1024


def c4_jax_tiny(**overrides) -> C4JaxConfig:
    """Tiny config (~1-2M params) for sub-second CPU parity & causality tests."""
    defaults = dict(
        vocab_size=256,
        max_seq_len=128,
        pad_token_id=0,
        compute_dtype="float32",
        d_tok=64,
        n_codec_enc_layers=2,
        n_codec_dec_layers=2,
        codec_n_heads=4,
        codec_swa_window=32,
        kda_chunk_size=16,
        d_model=96,
        n_core_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_top_k=2,
        moe_expert_dim=128,
        sigreg_num_slices=64,
        sigreg_num_knots=16,
        sigreg_max_ep_samples=256,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=16,
        fast_chunk_concepts=8,
        ce_chunk_tokens=128,
    )
    defaults.update(overrides)
    return C4JaxConfig(**defaults)


def c4_jax_reasoning(**overrides) -> C4JaxConfig:
    """Compact ~2.0-2.2M active preset for Exp 2 (multi-hop) & Exp 3 (RULER) on TPU."""
    defaults = dict(
        vocab_size=256,
        max_seq_len=1024,
        pad_token_id=0,
        compute_dtype="bfloat16",
        d_tok=128,
        n_codec_enc_layers=1,
        n_codec_dec_layers=1,
        codec_n_heads=4,
        codec_swa_window=64,
        kda_chunk_size=32,
        d_model=192,
        n_core_layers=1,
        n_heads=6,
        n_kv_heads=2,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_top_k=2,
        moe_expert_dim=256,
        use_sigreg=False,
        use_world_model=False,
        world_loss_weight=0.05,
        sigreg_loss_weight=0.03,
        sigreg_num_slices=128,
        sigreg_num_knots=16,
        improvement_loss_weight=0.05,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=32,
        fast_chunk_concepts=128,
        fast_init_lr=0.15,
        fast_write_surprise_only=False,
        ce_chunk_tokens=1024,
    )
    defaults.update(overrides)
    return C4JaxConfig(**defaults)


def c4_jax_micro_v4(**overrides) -> C4JaxConfig:
    """Exact PyTorch-matched pruned v4 micro preset (~58.9M total / ~44.8M active)."""
    defaults = dict(
        vocab_size=50257,
        max_seq_len=1024,
        compute_dtype="bfloat16",
        phase=1,
        chunking_mode="none",
        d_tok=384,
        n_codec_enc_layers=2,
        n_codec_dec_layers=2,
        codec_n_heads=6,
        codec_swa_window=128,
        kda_chunk_size=32,
        d_model=512,
        n_core_layers=2,
        n_heads=8,
        n_kv_heads=4,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=8,
        moe_top_k=2,
        moe_expert_dim=768,
        sigreg_loss_weight=0.03,
        world_loss_weight=0.15,
        sigreg_num_slices=256,
        sigreg_num_knots=32,
        sigreg_max_ep_samples=4096,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=48,
        fast_chunk_concepts=128,
        fast_write_surprise_only=False,
    )
    defaults.update(overrides)
    return C4JaxConfig(**defaults)


def baseline_jax_micro(arch: Literal["transformer_moe", "kda_moe"] = "transformer_moe", **overrides) -> BaselineJaxConfig:
    """Exact PyTorch-matched micro baseline (~91.6M / 47.4M active TF-MoE; ~93.4M / 49.2M KDA-MoE)."""
    defaults = dict(
        arch=arch,
        vocab_size=50257,
        max_seq_len=1024,
        compute_dtype="bfloat16",
        d_model=384,
        n_layers=10,
        n_heads=6,
        n_kv_heads=6,
        n_shared_experts=1,
        n_routed_experts=8,
        moe_top_k=2,
        moe_expert_dim=640,
    )
    defaults.update(overrides)
    return BaselineJaxConfig(**defaults)


def c4_jax_v6e_micro(**overrides) -> C4JaxConfig:
    """Trillium v6e-aligned preset: all MXU dims (d_tok, d_model, d_expert, vocab) are multiples of 256!

    ~96M total / ~74M active neural params (vocab=50432 = 197 * 256; GPT-2 IDs 0..50256 fit inside).
    """
    defaults = dict(
        vocab_size=50432,  # 197 * 256 for 256x256 Trillium MXUs
        max_seq_len=2048,
        pad_token_id=50256,
        compute_dtype="bfloat16",
        phase=1,
        chunking_mode="none",
        d_tok=512,
        n_codec_enc_layers=2,
        n_codec_dec_layers=2,
        codec_n_heads=8,
        codec_swa_window=256,
        kda_chunk_size=32,
        d_model=512,
        n_core_layers=4,
        n_heads=8,
        n_kv_heads=4,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=8,
        moe_top_k=2,
        moe_expert_dim=768,
        sigreg_loss_weight=0.03,
        world_loss_weight=0.15,
        sigreg_num_slices=256,
        sigreg_num_knots=32,
        sigreg_max_ep_samples=4096,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=64,
        fast_chunk_concepts=128,
        fast_write_surprise_only=False,
    )
    defaults.update(overrides)
    return C4JaxConfig(**defaults)


def baseline_jax_v6e_micro(arch: Literal["transformer_moe", "kda_moe"] = "transformer_moe", **overrides) -> BaselineJaxConfig:
    """Trillium v6e-aligned iso-active baseline matched to `c4_jax_v6e_micro` (all dims multiples of 256)."""
    defaults = dict(
        arch=arch,
        vocab_size=50432,
        max_seq_len=2048,
        compute_dtype="bfloat16",
        d_model=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        moe_top_k=2,
        moe_expert_dim=768,
    )
    defaults.update(overrides)
    return BaselineJaxConfig(**defaults)
