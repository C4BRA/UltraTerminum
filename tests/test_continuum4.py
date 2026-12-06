"""Exhaustive mathematical, strict-causality, and gradient-flow tests for Continuum-4 (C4)."""

from __future__ import annotations

import torch
import pytest

from continuum4.config import baseline_micro, c4_tiny
from continuum4.diagnostics import count_parameters
from continuum4.memory import (
    ULaCETMemoryPool,
    kda_chunkwise,
    kda_recurrent_reference,
    newton_schulz_5,
)
from continuum4.mhc import MHCStreamMixer, sinkhorn_knopp
from continuum4.model import BaselineMoEModel, Continuum4Model
from continuum4.routing import AuxLossFreeMoE
from continuum4.sigreg import SIGRegLoss, compute_collapse_diagnostics


def test_sigreg_distinguishes_isotropic_vs_collapsed():
    torch.manual_seed(0)
    loss_fn = SIGRegLoss(num_slices=256, num_knots=32)

    z_iso = torch.randn(512, 64)
    z_collapsed = torch.ones(512, 64) + 1e-4 * torch.randn(512, 64)

    l_iso = loss_fn(z_iso)
    l_col = loss_fn(z_collapsed)

    assert l_iso.item() < 0.08
    assert l_col.item() > 10.0 * l_iso.item()

    # Gradient optimization on SIGReg must expand low-rank collapsed embeddings toward full isotropic rank
    low_rank = torch.randn(256, 2) @ torch.randn(2, 32) * 0.2 + 0.01 * torch.randn(256, 32)
    z_opt = low_rank.clone().requires_grad_(True)
    diag_before = compute_collapse_diagnostics(z_opt)
    assert diag_before["effective_rank_ratio"] < 0.20

    opt = torch.optim.Adam([z_opt], lr=0.1)
    for _ in range(150):
        opt.zero_grad()
        loss_fn(z_opt).backward()
        opt.step()
    diag_after = compute_collapse_diagnostics(z_opt)
    assert diag_after["effective_rank_ratio"] > 0.70
    assert 0.6 < diag_after["mean_var"] < 1.4
    assert diag_after["off_diag_cov_rms"] < 0.12

    # Regression test for Exp 1 finding: rank-8 subspace scaled to unit mean_var MUST be penalized strongly!
    u_sub = torch.randn(512, 8)
    basis, _ = torch.linalg.qr(torch.randn(128, 8))
    z_subspace = (u_sub @ basis.T) * ((128.0 / 8.0) ** 0.5)  # mean_var == 1.0, yet rank == 8!
    z_full = torch.randn(512, 128)
    assert loss_fn(z_subspace).item() > 10.0 * loss_fn(z_full).item()


def test_sinkhorn_birkhoff_polytope_invariants():
    torch.manual_seed(1)
    # 1. Standard training dynamic range: tight Birkhoff convergence at 20 iters, exact at 60
    logits = torch.randn(16, 4, 4) * 3.0
    P = sinkhorn_knopp(logits, n_iters=20)
    assert torch.isfinite(P).all()
    assert (P >= 0).all()
    assert torch.allclose(P.sum(dim=-1), torch.ones(16, 4), atol=1.5e-2)
    assert torch.allclose(P.sum(dim=-2), torch.ones(16, 4), atol=1.5e-2)
    assert torch.linalg.svdvals(P).max().item() <= 1.005

    P_exact = sinkhorn_knopp(logits, n_iters=60)
    assert torch.allclose(P_exact.sum(dim=-1), torch.ones(16, 4), atol=1e-4)
    assert torch.allclose(P_exact.sum(dim=-2), torch.ones(16, 4), atol=1e-4)
    assert torch.linalg.svdvals(P_exact).max().item() <= 1.0005

    # 2. Extreme adversarial gradient spike: zero NaN/overflow and bounded spectral norm
    P_spike = sinkhorn_knopp(torch.randn(16, 4, 4) * 100.0, n_iters=20)
    assert torch.isfinite(P_spike).all()
    assert torch.linalg.svdvals(P_spike).max().item() <= 1.03

    # 3. Chaining 32 Birkhoff mixing steps preserves signal norm (zero explosion!)
    x = torch.randn(4, 4, 64)
    norm_0 = x.norm().item()
    for _ in range(32):
        P_step = sinkhorn_knopp(torch.randn(4, 4, 4) * 3.0, n_iters=20)
        x = torch.einsum("bij,bjd->bid", P_step, x)
    assert x.norm().item() <= norm_0 * 1.01


@pytest.mark.parametrize("decay_scale,bias", [(0.5, 2.5), (3.0, -1.0)])
def test_kda_chunkwise_matches_recurrent_exact(decay_scale: float, bias: float):
    """Test BOTH fast 4D factored path (bias=2.5, span<8) AND checkpointed 5D fallback (bias=-1.0, span>=8)."""
    torch.manual_seed(2)
    B, H, T, Dk, Dv = 2, 3, 53, 16, 16  # Intentionally non-multiple of chunk_size=16!
    q = torch.nn.functional.normalize(torch.randn(B, H, T, Dk), p=2, dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, Dk), p=2, dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, Dv, requires_grad=True)
    log_alpha = torch.nn.functional.logsigmoid(torch.randn(B, H, T, Dk) * decay_scale + bias)
    beta = torch.sigmoid(torch.randn(B, H, T))

    o_ref, s_ref = kda_recurrent_reference(q.detach(), k.detach(), v.detach(), log_alpha, beta)
    o_chk, s_chk = kda_chunkwise(q, k, v, log_alpha, beta, chunk_size=16)

    assert torch.allclose(o_chk.detach(), o_ref, atol=2e-4, rtol=2e-4)
    assert torch.allclose(s_chk.detach(), s_ref, atol=2e-4, rtol=2e-4)
    # Verify backward passes cleanly (including checkpointed 5D path!)
    (o_chk.square().mean() + s_chk.square().mean()).backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_bfloat16_autocast_forward_backward_and_diagnostics():
    """Regression test for CUDA/CPU BF16 autocast linalg_eigh / solve_triangular / SIGReg safety."""
    torch.manual_seed(99)
    cfg = c4_tiny(phase=3, max_seq_len=64, fast_chunk_concepts=4)
    model = Continuum4Model(cfg).train()
    x = torch.randint(1, cfg.vocab_size, (2, 48))
    y = torch.randint(1, cfg.vocab_size, (2, 48))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(x, targets=y, return_diagnostics=True)
        assert torch.isfinite(out.loss)
        assert out.metrics["effective_rank_ratio"] > 0.0
    out.loss.backward()
    assert torch.isfinite(model.tok_emb.weight.grad).all()


def test_newton_schulz_muon_orthogonality():
    torch.manual_seed(3)
    for shape in [(2, 4, 32, 64), (2, 4, 64, 32)]:
        G = torch.randn(*shape)
        O = newton_schulz_5(G, steps=5)
        assert torch.isfinite(O).all()
        sv = torch.linalg.svdvals(O)
        # Quintic Newton-Schulz concentrates nonzero singular values tightly near [0.6, 1.3]
        assert sv.max().item() < 1.5
        assert sv.min().item() > 0.3


def test_aux_loss_free_moe_primal_dual_balancing():
    torch.manual_seed(4)
    moe = AuxLossFreeMoE(d_model=32, d_expert=48, n_routed_experts=4, n_shared_experts=1, top_k=1, bias_lr=0.1)
    # Artificially skew router weights strongly toward expert 0 while preserving token diversity
    with torch.no_grad():
        moe.router.weight.normal_(std=0.15)
        moe.router.weight[0].add_(0.4)

    x = torch.randn(8, 32, 32) + 0.5
    moe.train()
    _ = moe(x)
    m0 = moe.update_load_balance_biases()
    assert m0["load_cv"] > 0.4

    # After primal-dual bias iterations (no backward pass needed!), load balances automatically
    for _ in range(50):
        _ = moe(x)
        m_last = moe.update_load_balance_biases()
    assert m_last["load_cv"] < m0["load_cv"] * 0.5


@pytest.mark.parametrize("phase", [1, 2, 3])
def test_strict_causality_all_phases(phase: int):
    """CRITICAL INTEGRITY TEST: Output logits[:t_cut+1] must be 100% invariant to input[t_cut+1:]."""
    torch.manual_seed(10 + phase)
    cfg = c4_tiny(
        phase=phase,
        max_seq_len=64,
        fast_chunk_concepts=4,
        use_engram=True,
        use_dynamic_chunking=True,
        use_sigreg=True,
        use_world_model=True,
        use_mhc=True,
        use_ulacet_memory=(phase >= 3),
        depth_routing_mode="predictive_gap",
    )
    model = Continuum4Model(cfg).eval()

    x1 = torch.randint(1, cfg.vocab_size, (2, 48))
    x2 = x1.clone()
    t_cut = 23
    # Completely randomize all future tokens strictly after t_cut
    x2[:, t_cut + 1 :] = torch.randint(1, cfg.vocab_size, (2, 48 - (t_cut + 1)))

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    max_diff = (out1.logits[:, : t_cut + 1] - out2.logits[:, : t_cut + 1]).abs().max().item()
    assert max_diff < 1e-4, f"CAUSALITY LEAK DETECTED in Phase {phase}: max_diff={max_diff}"


@pytest.mark.parametrize("arch", ["transformer_moe", "kda_moe"])
def test_strict_causality_baselines(arch: str):
    torch.manual_seed(20)
    cfg = baseline_micro(arch=arch, vocab_size=256, max_seq_len=64, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=96)
    model = BaselineMoEModel(cfg).eval()
    x1 = torch.randint(1, 256, (2, 40))
    x2 = x1.clone()
    t_cut = 19
    x2[:, t_cut + 1 :] = torch.randint(1, 256, (2, 40 - (t_cut + 1)))
    with torch.no_grad():
        o1 = model(x1).logits
        o2 = model(x2).logits
    assert (o1[:, : t_cut + 1] - o2[:, : t_cut + 1]).abs().max().item() < 1e-4


def test_end_to_end_gradients_phase3_including_fast_weights():
    """Verify every pillar (Engram, KDA, Chunker, SIGReg, mHC, MoE, and uLaCET fast weights) trains cleanly."""
    torch.manual_seed(30)
    cfg = c4_tiny(phase=3, max_seq_len=64, fast_chunk_concepts=4)
    model = Continuum4Model(cfg).train()

    x = torch.randint(1, cfg.vocab_size, (2, 48))
    y = torch.randint(1, cfg.vocab_size, (2, 48))

    out = model(x, targets=y, return_diagnostics=True)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    # Check gradients flow into every critical pillar parameter
    assert model.fast_pool is not None
    for name, p in [
        ("tok_emb", model.tok_emb.weight),
        ("engram_val", model.engram.val_proj.weight),
        ("chunker_enc", model.chunker.enc_to_core.weight),
        ("slow_prior", model.slow_prior[1].weight),
        ("world_head", model.world_head.heads[0][0].weight),
        ("mhc_bias_res", model.core_layers[0].mhc_attn.bias_res),
        ("fast_w_up_0", model.fast_pool.w_up_0),
        ("fast_w_down_0", model.fast_pool.w_down_0),
        ("fast_log_lr", model.fast_pool.log_lr),
        ("fast_log_elastic", model.fast_pool.log_elastic),
    ]:
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"

    stats = model.post_optimizer_step()
    assert "moe_load_cv" in stats
    assert "fast_state_mb_per_seq" in out.metrics
    assert out.metrics["fast_state_mb_per_seq"] > 0.0

    # Verify parameter counter works cleanly
    p_counts = count_parameters(model)
    assert p_counts["active_neural_params"] < p_counts["total_params"]
