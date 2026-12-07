"""Configuration dataclasses and matched presets for Continuum-4 (C4) and baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple


@dataclass
class C4Config:
    """Configuration for the Continuum-4 (C4) four-pillar architecture.

    Phases (Progressive Awakening Curriculum):
        1: Manifold & Codec Grounding (Tier 0 + Slow MoE + SIGReg + Multi-Horizon WM; K=1, Fast Pool OFF)
        2: Recurrent Depth Awakening (+ 4-Lane mHC Loops K=1..max_loops + Gap-Bucketed Depth + TRM Supervision)
        3: Episodic Plasticity Awakening (+ Globally Shared uLaCET-MoE Muon/Elastic Fast Weights on Gap e_t)
        4: Full Embodied / Unbounded System-2 Mode
    """

    # Vocabulary & sequence
    vocab_size: int = 50257  # GPT-2 BPE by default (set 256 for raw UTF-8 byte mode)
    max_seq_len: int = 2048
    pad_token_id: int = 50256

    # Progressive awakening phase & ablation switches
    phase: int = 3
    use_engram: bool = True
    use_dynamic_chunking: bool = True
    chunking_mode: Literal["hnet", "fixed_stride", "none"] = "hnet"
    use_sigreg: bool = True
    sigreg_on_world_lane: bool = False  # True = apply SIGReg only to mHC Lane 1 (z_world)
    use_world_model: bool = True
    detach_ce_at_concept: bool = False  # Backup pivot arm for Test A if CE/SIGReg clash
    use_mhc: bool = True
    use_ulacet_memory: bool = True
    fast_deep_write: bool = False  # True = write deep refined Lane 2 state (true uTTT cross-depth write!)
    chunk_core_always: bool = False  # If True, always chunk Tier 1 attention at fast_chunk_concepts (for fair Exp 3!)
    depth_routing_mode: Literal["predictive_gap", "learned_mor", "uniform", "random"] = "predictive_gap"
    trm_detached_loops: bool = True  # Detach cross-loop state for loops 1..K-1 (O(1) BPTT memory)

    # Tier 0: Uniform Peripheral Codec
    d_tok: int = 384
    n_codec_enc_layers: int = 2
    n_codec_dec_layers: int = 2
    codec_n_heads: int = 6
    codec_swa_window: int = 128
    codec_all_attn: bool = False  # True = replace Tier-0 KDA layers with SWA (for Exp 7 attribution)
    kda_chunk_size: int = 32
    engram_table_size: int = 32768
    engram_d_emb: int = 64
    engram_n_heads: int = 4  # 2 bigram + 2 trigram hash heads

    # Dynamic Concept Chunking (H-Net style)
    target_compression_ratio: float = 4.0  # ~4 tokens -> 1 concept
    chunk_ratio_loss_weight: float = 0.05

    # Tier 1: 4-Lane mHC Looped Cognitive Core
    d_model: int = 512
    n_core_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 4
    n_lanes: int = 4  # [0: tactical_fast, 1: world_state, 2: memory_port, 3: slow_goal]
    slow_lane_stride: int = 2  # Lane 3 updates every M inner loops
    sinkhorn_iters: int = 12
    max_loops: int = 4
    loop_target_fracs: Tuple[float, ...] = (1.0, 0.50, 0.25, 0.125)
    depth_priority_delta_weight: float = 0.25  # gamma in s_t + gamma * ||Delta H||
    depth_bias_lr: float = 0.02

    # Pillar 4: Aux-Loss-Free Slow Reasoning MoE
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dim: int = 768
    moe_bias_lr: float = 0.005

    # Pillar 3: Collapse-Free Latent World Model (LeJEPA / SIGReg + Fast LeWorldModel)
    world_horizons: Tuple[int, ...] = (1, 2, 4)
    world_horizon_weights: Tuple[float, ...] = (1.0, 0.5, 0.25)
    world_loss_weight: float = 0.15
    sigreg_loss_weight: float = 0.03  # Calibrated near published ~0.01-0.05 LM anisotropy/PPL sweet spot
    sigreg_num_slices: int = 256
    sigreg_num_knots: int = 32
    world_detach_target: bool = True  # Prevent encoder from collapsing future target c_{t+delta}
    improvement_loss_weight: float = 0.10  # TRM monotonic deep-improvement loss across loops

    # Pillar 1: Globally Shared uLaCET-MoE (LaCT + ETTT + uTTT-MoE + GAP-TTT)
    n_fast_experts: int = 4
    fast_top_k: int = 2
    fast_rank: int = 48
    fast_chunk_concepts: int = 64  # Large concept chunk (~256 tokens at Micro, 256-512 at Nano)
    fast_muon_steps: int = 5
    fast_init_lr: float = 0.08
    fast_elastic_weight: float = 0.05
    fast_fisher_ema: float = 0.90
    fast_anchor_ema: float = 0.90
    fast_write_surprise_only: bool = True  # GAP-TTT: write predictive gap e_t instead of full c_t

    # General regularization
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6

    def active_loops_for_phase(self) -> int:
        if self.phase <= 1:
            return 1
        return self.max_loops

    def ulacet_enabled_for_phase(self) -> bool:
        return self.use_ulacet_memory and self.phase >= 3


@dataclass
class BaselineConfig:
    """Configuration for iso-FLOP/iso-active-param baseline models (Transformer+MoE or KDA+MoE)."""

    arch: Literal["transformer_moe", "kda_moe"] = "transformer_moe"
    vocab_size: int = 50257
    max_seq_len: int = 2048
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dim: int = 768
    moe_bias_lr: float = 0.005
    kda_chunk_size: int = 32
    kda_hybrid_ratio: int = 3  # 3 KDA layers : 1 full causal attention layer
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def c4_tiny(**overrides) -> C4Config:
    """Tiny config (~2-4M params) for sub-second local CPU/MPS unit & causality tests."""
    defaults = dict(
        vocab_size=256,
        max_seq_len=128,
        pad_token_id=0,
        d_tok=64,
        n_codec_enc_layers=2,
        n_codec_dec_layers=2,
        codec_n_heads=4,
        codec_swa_window=32,
        kda_chunk_size=16,
        engram_table_size=512,
        engram_d_emb=16,
        engram_n_heads=4,
        target_compression_ratio=4.0,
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
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=16,
        fast_chunk_concepts=8,
    )
    defaults.update(overrides)
    return C4Config(**defaults)


def c4_reasoning(**overrides) -> C4Config:
    """Compact ~3M-param mechanistic preset for fast algorithmic reasoning & multi-chunk RULER grokking."""
    defaults = dict(
        vocab_size=256,
        max_seq_len=1024,
        pad_token_id=0,
        d_tok=128,
        n_codec_enc_layers=1,
        n_codec_dec_layers=1,
        codec_n_heads=4,
        codec_swa_window=64,
        kda_chunk_size=32,
        engram_table_size=1024,
        engram_d_emb=16,
        engram_n_heads=2,
        target_compression_ratio=4.0,
        d_model=192,
        n_core_layers=1,  # 1 core layer -> Loop-1 cannot solve 3-4 hop chains without latent recurrence!
        n_heads=6,
        n_kv_heads=2,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_top_k=2,
        moe_expert_dim=256,
        world_loss_weight=0.05,   # Keep auxiliary losses light vs algorithmic task CE
        sigreg_loss_weight=0.10,
        sigreg_num_slices=128,
        sigreg_num_knots=16,
        improvement_loss_weight=0.05,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=32,
        fast_chunk_concepts=32,
        fast_init_lr=0.15,
    )
    defaults.update(overrides)
    return C4Config(**defaults)


def c4_micro(**overrides) -> C4Config:
    """Micro config (~45-65M total / ~25-35M active) tailored for rapid 15-30 min Colab L4 ablations."""
    defaults = dict(
        vocab_size=50257,
        max_seq_len=1024,
        d_tok=384,
        n_codec_enc_layers=2,
        n_codec_dec_layers=2,
        codec_n_heads=6,
        codec_swa_window=128,
        kda_chunk_size=32,
        engram_table_size=32768,
        engram_d_emb=64,
        engram_n_heads=4,
        target_compression_ratio=4.0,
        d_model=512,
        n_core_layers=2,
        n_heads=8,
        n_kv_heads=4,
        max_loops=4,
        n_shared_experts=1,
        n_routed_experts=8,
        moe_top_k=2,
        moe_expert_dim=768,
        sigreg_num_slices=256,
        sigreg_num_knots=32,
        n_fast_experts=4,
        fast_top_k=2,
        fast_rank=48,
        fast_chunk_concepts=64,
    )
    defaults.update(overrides)
    return C4Config(**defaults)


def c4_micro_v4(**overrides) -> C4Config:
    """Pruned v4 BPE backbone (~58.9M total / ~44.8M active): drops H-Net & layer-0 Engram (killed by Exp 5),
    uses calibrated SIGReg w=0.03 (passed Exp 1 v3), and raw FullTarget fast writes (beat GAP 3/3 in Exp 3 v3)."""
    defaults = dict(
        use_engram=False,
        use_dynamic_chunking=False,
        chunking_mode="none",
        sigreg_loss_weight=0.03,
        world_loss_weight=0.15,
        fast_write_surprise_only=False,
    )
    defaults.update(overrides)
    return c4_micro(**defaults)


def c4_nano(**overrides) -> C4Config:
    """Nano config (~220M neural + CPU Engram / ~90M active) for Colab A100 scaling & RULER showdowns."""
    defaults = dict(
        vocab_size=50257,
        max_seq_len=4096,
        d_tok=512,
        n_codec_enc_layers=4,
        n_codec_dec_layers=4,
        codec_n_heads=8,
        codec_swa_window=256,
        kda_chunk_size=32,
        engram_table_size=131072,
        engram_d_emb=96,
        engram_n_heads=4,
        target_compression_ratio=4.0,
        d_model=768,
        n_core_layers=4,
        n_heads=12,
        n_kv_heads=4,
        max_loops=4,
        n_shared_experts=2,
        n_routed_experts=12,
        moe_top_k=2,
        moe_expert_dim=1024,
        sigreg_num_slices=512,
        sigreg_num_knots=32,
        n_fast_experts=8,
        fast_top_k=2,
        fast_rank=64,
        fast_chunk_concepts=128,
    )
    defaults.update(overrides)
    return C4Config(**defaults)


def baseline_micro(arch: Literal["transformer_moe", "kda_moe"] = "transformer_moe", **overrides) -> BaselineConfig:
    """Iso-active-param baseline strictly matched to c4_micro (~46M active neural params) for fair Colab L4 tests."""
    defaults = dict(
        arch=arch,
        vocab_size=50257,
        max_seq_len=1024,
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
    return BaselineConfig(**defaults)
