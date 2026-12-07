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
    m0 = moe.update_load_balance_biases(return_metrics=True)
    assert m0["load_cv"] > 0.4

    # After primal-dual bias iterations (no backward pass needed!), load balances automatically
    for _ in range(50):
        _ = moe(x)
        m_last = moe.update_load_balance_biases(return_metrics=True)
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

    stats = model.post_optimizer_step(return_metrics=True)
    assert "moe_load_cv" in stats
    assert "fast_state_mb_per_seq" in out.metrics
    assert out.metrics["fast_state_mb_per_seq"] > 0.0

    # Verify parameter counter works cleanly
    p_counts = count_parameters(model)
    assert p_counts["active_neural_params"] < p_counts["total_params"]


def test_optimizations_exact_mathematical_equivalence():
    """Lightweight (<20MB RAM) exact equivalence checks for v2.1 speed optimizations."""
    from continuum4.model import _chunked_lm_cross_entropy

    torch.manual_seed(77)

    # 1. Multiplicative Sinkhorn == log-space Sinkhorn on tanh-capped logits
    logits = torch.randn(8, 4, 4) * 3.0
    p_fast = sinkhorn_knopp(logits, n_iters=12, logit_cap=5.0)
    log_m = 5.0 * torch.tanh(logits / 5.0)
    for _ in range(12):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    p_log = torch.exp(log_m)
    assert torch.allclose(p_fast, p_log, atol=1e-5, rtol=1e-5)

    # 2. Chunked LM cross-entropy == exact full cross-entropy (with ignore_index=-100)
    h = torch.randn(3, 50, 32, requires_grad=True)
    h_ref = h.detach().clone().requires_grad_(True)
    w = torch.randn(128, 32, requires_grad=True)
    w_ref = w.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 128, (3, 50))
    targets[0, :10] = -100

    loss_ref = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(h_ref, w_ref).view(-1, 128), targets.view(-1), ignore_index=-100
    )
    loss_chk = _chunked_lm_cross_entropy(h, w, targets, chunk_tokens=37)
    assert torch.allclose(loss_chk, loss_ref, atol=1e-5)
    loss_ref.backward()
    loss_chk.backward()
    assert torch.allclose(h.grad, h_ref.grad, atol=1e-5)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-5)

    # 3. Stacked-weight zero-sync AuxLossFreeMoE == naive per-expert top-k loop
    moe = AuxLossFreeMoE(d_model=24, d_expert=32, n_routed_experts=4, n_shared_experts=1, top_k=2).eval()
    x = torch.randn(2, 12, 24)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 8:] = False
    y_fast = moe(x, active_mask=mask)

    # Naive reference
    x_f = x.view(-1, 24)
    raw = torch.sigmoid(moe.router(x_f))
    _, idx = torch.topk(raw + moe.expert_bias, k=2, dim=-1)
    rw = torch.gather(raw, -1, idx)
    rw = rw / rw.sum(-1, keepdim=True)
    y_ref = moe.shared_experts[0](x_f)
    for ti in range(x_f.shape[0]):
        if not mask.view(-1)[ti]:
            y_ref[ti] = 0.0
            continue
        for si in range(2):
            ei = int(idx[ti, si])
            gu = x_f[ti] @ moe.routed_w_gate_up[ei]
            g, u = gu.chunk(2, dim=-1)
            y_ref[ti] = y_ref[ti] + rw[ti, si] * ((torch.nn.functional.silu(g) * u) @ moe.routed_w_down[ei])
    assert torch.allclose(y_fast, y_ref.view_as(x), atol=1e-5)

    # 4. Tiny zero-sync verification inside Phase 3 forward (only 1 sync allowed: chunker m_max!)
    from torch.utils._python_dispatch import TorchDispatchMode

    class SyncTracker(TorchDispatchMode):
        def __init__(self):
            self.syncs = []
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            n = str(func)
            if "_local_scalar_dense" in n or "nonzero" in n:
                self.syncs.append(n)
            return func(*args, **(kwargs or {}))

    cfg = c4_tiny(phase=3, max_seq_len=64, fast_chunk_concepts=8)
    m = Continuum4Model(cfg).train()
    xt = torch.randint(1, 256, (2, 48))
    yt = torch.randint(1, 256, (2, 48))
    with SyncTracker() as st:
        _ = m(xt, targets=yt, return_diagnostics=False, need_logits=False)
    # Down from 162 hard GPU->CPU syncs to <= 1 (just chunker m_max)!
    assert len(st.syncs) <= 1, f"Unexpected GPU->CPU syncs in hot path: {st.syncs}"


def test_fixed_stride_chunking_causality_zero_sync_and_no_dead_params():
    """Verify fixed_stride chunking is strictly causal, has 0 host syncs, and drops router params."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class SyncTracker(TorchDispatchMode):
        def __init__(self):
            self.syncs = []
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            n = str(func)
            if "_local_scalar_dense" in n or "nonzero" in n:
                self.syncs.append(n)
            return func(*args, **(kwargs or {}))

    torch.manual_seed(101)
    cfg = c4_tiny(phase=3, max_seq_len=64, fast_chunk_concepts=4, chunking_mode="fixed_stride")
    model = Continuum4Model(cfg).eval()
    assert model.chunker.q_router is None and model.chunker.k_router is None

    x1 = torch.randint(1, cfg.vocab_size, (2, 48))
    x2 = x1.clone()
    t_cut = 23
    x2[:, t_cut + 1 :] = torch.randint(1, cfg.vocab_size, (2, 48 - (t_cut + 1)))
    with torch.no_grad():
        o1 = model(x1).logits
        o2 = model(x2).logits
    assert (o1[:, : t_cut + 1] - o2[:, : t_cut + 1]).abs().max().item() < 1e-4

    model.train()
    y = torch.randint(1, cfg.vocab_size, (2, 48))
    with SyncTracker() as st:
        out = model(x1, targets=y, return_diagnostics=False, need_logits=False)
    assert len(st.syncs) == 0, f"Expected ZERO host syncs in fixed_stride mode, got: {st.syncs}"
    out.loss.backward()
    assert torch.isfinite(model.chunker.enc_to_core.weight.grad).all()


def test_sigreg_on_world_lane_forward_backward():
    """Verify mHC Lane-1 split SIGReg + aligned improvement_loss run cleanly with finite grads."""
    torch.manual_seed(102)
    cfg = c4_tiny(
        phase=2, max_seq_len=64, sigreg_on_world_lane=True,
        use_sigreg=True, use_world_model=True, sigreg_loss_weight=0.05,
    )
    model = Continuum4Model(cfg).train()
    x = torch.randint(1, cfg.vocab_size, (2, 48))
    y = torch.randint(1, cfg.vocab_size, (2, 48))
    out = model(x, targets=y, return_diagnostics=True)
    assert torch.isfinite(out.loss)
    assert out.metrics["effective_rank_ratio"] > 0.0
    assert "loop_monotonic_gain" in out.metrics
    out.loss.backward()
    assert model.lane_init_proj.weight.grad is not None and torch.isfinite(model.lane_init_proj.weight.grad).all()
    assert model.world_head.heads[0][0].weight.grad.abs().sum().item() > 0.0


def test_fast_deep_write_causality_and_gradients():
    """Verify uTTT cross-depth Lane-2 write preserves strict causality and trains end-to-end."""
    torch.manual_seed(103)
    cfg = c4_tiny(phase=3, max_seq_len=64, fast_chunk_concepts=4, fast_deep_write=True)
    model = Continuum4Model(cfg).eval()
    x1 = torch.randint(1, cfg.vocab_size, (2, 48))
    x2 = x1.clone()
    t_cut = 23
    x2[:, t_cut + 1 :] = torch.randint(1, cfg.vocab_size, (2, 48 - (t_cut + 1)))
    with torch.no_grad():
        o1 = model(x1).logits
        o2 = model(x2).logits
    assert (o1[:, : t_cut + 1] - o2[:, : t_cut + 1]).abs().max().item() < 1e-4

    model.train()
    y = torch.randint(1, cfg.vocab_size, (2, 48))
    out = model(x1, targets=y, return_diagnostics=False, need_logits=False)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.fast_pool is not None
    assert model.fast_pool.w_up_0.grad.abs().sum().item() > 0.0
    assert model.fast_pool.w_down_0.grad.abs().sum().item() > 0.0
    assert torch.isfinite(model.fast_pool.w_up_0.grad).all()


def test_ruler_single_query_and_bag_of_values_ceiling():
    """Verify single_query_only kills prior-answer leakage and aligns exactly with dense query #0."""
    from continuum4.data import MultiChunkRulerGenerator

    gen = MultiChunkRulerGenerator(vocab_size=256, seq_len=128, n_keys=32, n_values=32, needles_per_zone=2, seed=7)
    assert abs(gen.bag_of_values_ceiling_pct() - 15.234375) < 1e-6

    x_sq, y_sq, ap_sq, z_sq, sv_sq = gen.next_batch(
        8, torch.device("cpu"), single_query_only=True, return_seen_vals=True
    )
    assert ap_sq.shape == (8, 1) and z_sq.shape == (8, 1) and sv_sq.shape == (8, 8)
    assert ((y_sq != -100).sum(dim=1) == 1).all()
    for b in range(8):
        gold = int(y_sq[b, ap_sq[b, 0]].item())
        assert gold in sv_sq[b].tolist()

    _, y_d, ap_d, _, sv_d = gen.next_batch(
        4, torch.device("cpu"), single_query_only=False, return_seen_vals=True
    )
    assert ap_d.shape == (4, 8) and sv_d.shape == (4, 8)
    assert ((y_d != -100).sum(dim=1) == 8).all()
    assert int(ap_d[0, 0].item()) == int(ap_sq[0, 0].item())


def test_experiment_scripts_compile_cleanly():
    """Syntax-check all experiment entrypoints (zero model allocation)."""
    import py_compile
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parents[1] / "experiments"
    scripts = sorted(exp_dir.glob("*.py"))
    assert len(scripts) >= 9
    for s in scripts:
        py_compile.compile(str(s), doraise=True)


def test_v4_unchunked_all_valid_fast_path_and_sigreg_cap():
    """Verify chunking_mode='none' FlashAttention path has 0 host syncs, strict causality, and capped EP."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class SyncTracker(TorchDispatchMode):
        def __init__(self):
            self.syncs = []
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            n = str(func)
            if "_local_scalar_dense" in n or "nonzero" in n:
                self.syncs.append(n)
            return func(*args, **(kwargs or {}))

    torch.manual_seed(201)
    for codec_all_attn, use_mhc in [(False, True), (True, False)]:
        cfg = c4_tiny(
            phase=2, max_loops=2, max_seq_len=64,
            use_engram=False, use_dynamic_chunking=False, chunking_mode="none",
            codec_all_attn=codec_all_attn, use_mhc=use_mhc,
            depth_routing_mode="uniform", use_sigreg=True, use_world_model=True,
        )
        m = Continuum4Model(cfg).eval()
        x1 = torch.randint(1, cfg.vocab_size, (2, 40))
        x2 = x1.clone()
        x2[:, 21:] = torch.randint(1, cfg.vocab_size, (2, 19))
        with torch.no_grad():
            assert (m(x1).logits[:, :21] - m(x2).logits[:, :21]).abs().max().item() < 1e-4

        m.train()
        y = torch.randint(1, cfg.vocab_size, (2, 40))
        with SyncTracker() as st:
            out = m(x1, targets=y, return_diagnostics=False, need_logits=False)
        assert len(st.syncs) == 0, f"Unexpected sync in unchunked fast path: {st.syncs}"
        out.loss.backward()
        assert torch.isfinite(m.tok_emb.weight.grad).all()

    # Capped Epps-Pulley matches exact scale on N > max_ep_samples with finite grads
    sr = SIGRegLoss(num_slices=64, num_knots=16, max_ep_samples=128)
    z = torch.randn(512, 32, requires_grad=True)
    loss = sr(z)
    assert torch.isfinite(loss) and loss.item() < 0.25
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_v4_world_r2_calibration_and_lanesplit_aux_concepts():
    """Verify normalized world R^2 yields ~1 for exact, ~0 for mean pred, and LaneSplit returns aux concepts."""
    torch.manual_seed(202)
    cfg = c4_tiny(
        phase=1, max_seq_len=48, chunking_mode="none", use_dynamic_chunking=False,
        sigreg_on_world_lane=True, use_sigreg=True, use_world_model=True,
    )
    m = Continuum4Model(cfg).eval()
    target = torch.randn(4, 20, cfg.d_model)
    exact_preds = [
        torch.cat([target[:, d:, :], torch.zeros(4, d, cfg.d_model)], dim=1)
        for d in cfg.world_horizons
    ]
    r2_exact = m._compute_world_r2(exact_preds, target, None)
    assert r2_exact["world_r2_h1"] > 0.999 and r2_exact["world_r2_mean"] > 0.999

    mean_preds = [target.mean(dim=(0, 1), keepdim=True).expand_as(target) for _ in cfg.world_horizons]
    r2_mean = m._compute_world_r2(mean_preds, target, None)
    assert abs(r2_mean["world_r2_h1"]) < 0.05

    x = torch.randint(1, cfg.vocab_size, (2, 32))
    y = torch.randint(1, cfg.vocab_size, (2, 32))
    with torch.no_grad():
        out = m(x, targets=y, return_concepts_only=True, need_logits=False)
    assert out.concepts_for_diag is not None and out.aux_concepts_for_diag is not None
    assert "world_r2_h1" in out.metrics and "slow_prior_r2" in out.metrics


def test_v4_non_overlapping_single_pass_batcher():
    """Verify RealTextBatcher yields strictly disjoint windows inside epoch 1 and resets deterministically."""
    import numpy as np
    from continuum4.data import RealTextBatcher

    rb = object.__new__(RealTextBatcher)
    rb.seq_len = 16
    rb.byte_mode = False
    rb.data = np.arange(500, dtype=np.int32)  # (500 - 1) // 16 = 31 disjoint windows
    rb._init_windows(seed=42)
    assert rb._n_win == 31

    seen_starts = []
    for _ in range(7):
        xb, yb = rb.next_batch(4, torch.device("cpu"))
        assert xb.shape == (4, 16) and (yb == xb + 1).all()
        seen_starts.extend(xb[:, 0].tolist())
    assert len(seen_starts) == 28 and len(set(seen_starts)) == 28  # 0% overlap!

    # Wrap cleanly past epoch 1 without OOB
    xb_wrap, yb_wrap = rb.next_batch(6, torch.device("cpu"))
    assert xb_wrap.shape == (6, 16) and (yb_wrap == xb_wrap + 1).all()

    # Deterministic reset reproduces exact first batch
    rb.reset_rng(42)
    xb0, _ = rb.next_batch(4, torch.device("cpu"))
    assert xb0[:, 0].tolist() == seen_starts[:4]


def test_v4_engram_odd_primes_and_iteradaln_slice():
    """Verify Engram hash multipliers are all odd and IterAdaLN row-slice matches Embedding."""
    from continuum4.memory import EngramMemory
    from continuum4.mhc import IterAdaLN

    eng = EngramMemory(d_tok=32, table_size=64, d_emb=8, n_heads=6)
    assert ((eng.ha % 2) == 1).all()
    assert ((eng.hb % 2) == 1).all()
    assert ((eng.hc % 2) == 1).all()

    adaln = IterAdaLN(d_model=16, max_loops=4)
    torch.nn.init.normal_(adaln.proj.weight, std=0.1)
    x = torch.randn(2, 5, 16)
    h1, g1 = adaln(x, loop_idx=2)
    cond_ref = adaln.proj(adaln.loop_emb(torch.tensor(2, dtype=torch.long)))
    s, sh, gr = cond_ref.chunk(3, dim=-1)
    h_ref = adaln.norm(x) * (1.0 + s) + sh
    assert torch.allclose(h1, h_ref, atol=1e-6) and torch.allclose(g1, gr, atol=1e-6)
    (h1.sum() + g1.sum()).backward()
    assert adaln.loop_emb.weight.grad[2].abs().sum().item() > 0.0
    assert adaln.loop_emb.weight.grad[0].abs().sum().item() == 0.0


def test_v4_preset_defaults_and_full_target_deep_write():
    """Check c4_micro_v4 defaults (config only, zero RAM) and FullTarget-DeepWrite + CE-only skip."""
    from continuum4.config import c4_micro_v4

    v4 = c4_micro_v4()
    assert not v4.use_engram and v4.chunking_mode == "none" and not v4.use_dynamic_chunking
    assert v4.sigreg_loss_weight == 0.03 and v4.fast_write_surprise_only is False

    torch.manual_seed(205)
    cfg = c4_tiny(
        phase=3, max_seq_len=48, fast_chunk_concepts=12,
        use_engram=False, use_dynamic_chunking=False, chunking_mode="none",
        use_sigreg=False, use_world_model=False,
        fast_write_surprise_only=False, fast_deep_write=True,
    )
    m = Continuum4Model(cfg).train()
    x = torch.randint(1, cfg.vocab_size, (2, 36))
    y = torch.randint(1, cfg.vocab_size, (2, 36))
    out = m(x, targets=y, return_diagnostics=False, need_logits=False)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert m.fast_pool is not None and m.fast_pool.w_up_0.grad.abs().sum().item() > 0.0
    # world_head was skipped because use_world_model=False -> zero grad (None)
    assert m.world_head.heads[0][0].weight.grad is None
