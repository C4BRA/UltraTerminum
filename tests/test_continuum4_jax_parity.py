"""Exhaustive numerical parity (PyTorch <-> JAX FP32), strict causality, and TPU JIT tests.

PyTorch comparison tests automatically `importorskip("torch")` so this test file ALSO runs
cleanly inside pure-JAX Google Colab TPU VMs without installing PyTorch!
All models use `c4_tiny` so peak host RAM stays well below 600 MB.
"""

from __future__ import annotations

import os
import py_compile
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from continuum4_jax import (
    BaselineMoEJaxModel,
    BufferState,
    Continuum4JaxModel,
    baseline_jax_micro,
    baseline_jax_v6e_micro,
    c4_jax_tiny,
    c4_jax_v6e_micro,
    count_parameters_jax,
)
from continuum4_jax.data_np import MultiChunkRulerGenerator, RealTextBatcher
from continuum4_jax.memory import (
    KDALinearAttention as JaxKDA,
    ULaCETMemoryPool as JaxULaCET,
    kda_chunkwise as jax_kda_chunkwise,
    kda_recurrent_reference as jax_kda_ref,
    newton_schulz_5 as jax_ns5,
)
from continuum4_jax.mhc import (
    IterAdaLN as JaxIterAdaLN,
    MHCStreamMixer as JaxMHC,
    RMSNorm as JaxRMSNorm,
    sinkhorn_knopp as jax_sinkhorn,
)
from continuum4_jax.model import _chunked_lm_cross_entropy as jax_chunked_ce
from continuum4_jax.routing import AuxLossFreeMoE as JaxMoE
from continuum4_jax.sigreg import SIGRegLoss as JaxSIGReg, compute_collapse_diagnostics_np


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    yield
    jax.clear_caches()


def _t2j(t) -> jax.Array:
    return jnp.asarray(t.detach().cpu().float().numpy())


def _copy_linear_t(pt_lin, jax_param):
    jax_param[...] = _t2j(pt_lin.weight.T)


def _copy_kda(pt_m, jax_m):
    _copy_linear_t(pt_m.qkv_proj, jax_m.qkv_w)
    _copy_linear_t(pt_m.alpha_proj[0], jax_m.alpha_w1)
    _copy_linear_t(pt_m.alpha_proj[1], jax_m.alpha_w2)
    jax_m.alpha_b2[...] = _t2j(pt_m.alpha_proj[1].bias)
    _copy_linear_t(pt_m.beta_proj, jax_m.beta_w)
    jax_m.beta_b[...] = _t2j(pt_m.beta_proj.bias)
    _copy_linear_t(pt_m.out_gate, jax_m.out_gate_w)
    jax_m.out_norm.weight[...] = _t2j(pt_m.out_norm.weight)
    _copy_linear_t(pt_m.out_proj, jax_m.out_w)
    jax_m.conv_w[...] = _t2j(pt_m.short_conv.weight)
    jax_m.conv_b[...] = _t2j(pt_m.short_conv.bias)


def _copy_attn(pt_a, jax_a):
    _copy_linear_t(pt_a.q_proj, jax_a.q_w)
    _copy_linear_t(pt_a.k_proj, jax_a.k_w)
    _copy_linear_t(pt_a.v_proj, jax_a.v_w)
    _copy_linear_t(pt_a.o_proj, jax_a.o_w)


def _copy_swiglu(pt_s, jax_s):
    _copy_linear_t(pt_s.w_gate_up, jax_s.w_gate_up)
    _copy_linear_t(pt_s.w_down, jax_s.w_down)


def _copy_moe(pt_m, jax_m):
    _copy_linear_t(pt_m.router, jax_m.router_w)
    for pe, je in zip(pt_m.shared_experts, jax_m.shared_experts):
        _copy_swiglu(pe, je)
    jax_m.routed_w_gate_up[...] = _t2j(pt_m.routed_w_gate_up)
    jax_m.routed_w_down[...] = _t2j(pt_m.routed_w_down)
    jax_m.expert_bias[...] = _t2j(pt_m.expert_bias)


def _copy_adaln(pt_a, jax_a):
    jax_a.norm.weight[...] = _t2j(pt_a.norm.weight)
    jax_a.loop_emb[...] = _t2j(pt_a.loop_emb.weight)
    _copy_linear_t(pt_a.proj, jax_a.proj_w)
    jax_a.proj_b[...] = _t2j(pt_a.proj.bias)


def _copy_mhc(pt_m, jax_m):
    jax_m.norm.weight[...] = _t2j(pt_m.norm.weight)
    _copy_linear_t(pt_m.dyn_pre, jax_m.dyn_pre_w)
    _copy_linear_t(pt_m.dyn_post, jax_m.dyn_post_w)
    _copy_linear_t(pt_m.dyn_res, jax_m.dyn_res_w)
    jax_m.alpha_pre[...] = _t2j(pt_m.alpha_pre)
    jax_m.alpha_post[...] = _t2j(pt_m.alpha_post)
    jax_m.alpha_res[...] = _t2j(pt_m.alpha_res)
    jax_m.bias_pre[...] = _t2j(pt_m.bias_pre)
    jax_m.bias_post[...] = _t2j(pt_m.bias_post)
    jax_m.bias_res[...] = _t2j(pt_m.bias_res)


def _copy_ulacet(pt_u, jax_u):
    jax_u.w_up_0[...] = _t2j(pt_u.w_up_0)
    jax_u.w_gate_0[...] = _t2j(pt_u.w_gate_0)
    jax_u.w_down_0[...] = _t2j(pt_u.w_down_0)
    _copy_linear_t(pt_u.q_proj, jax_u.q_w)
    _copy_linear_t(pt_u.k_proj, jax_u.k_w)
    _copy_linear_t(pt_u.v_proj, jax_u.v_w)
    _copy_linear_t(pt_u.out_proj, jax_u.out_w)
    jax_u.q_norm.weight[...] = _t2j(pt_u.q_norm.weight)
    jax_u.k_norm.weight[...] = _t2j(pt_u.k_norm.weight)
    jax_u.out_norm.weight[...] = _t2j(pt_u.out_norm.weight)
    jax_u.log_lr[...] = _t2j(pt_u.log_lr)
    jax_u.log_elastic[...] = _t2j(pt_u.log_elastic)
    _copy_linear_t(pt_u.router, jax_u.router_w)
    jax_u.expert_bias[...] = _t2j(pt_u.expert_bias)


def _copy_baseline(pt_model, jax_model):
    jax_model.tok_emb[...] = _t2j(pt_model.tok_emb.weight)
    for pb, jb in zip(pt_model.blocks, jax_model.blocks):
        jb.norm1.weight[...] = _t2j(pb.norm1.weight)
        if pb.use_kda:
            _copy_kda(pb.mixer, jb.mixer)
        else:
            _copy_attn(pb.mixer, jb.mixer)
        jb.norm2.weight[...] = _t2j(pb.norm2.weight)
        _copy_moe(pb.moe, jb.moe)
    jax_model.final_norm.weight[...] = _t2j(pt_model.final_norm.weight)


def _copy_c4(pt_model, jax_model):
    jax_model.tok_emb[...] = _t2j(pt_model.tok_emb.weight)
    for pb, jb in zip(pt_model.enc_blocks, jax_model.enc_blocks):
        jb.norm1.weight[...] = _t2j(pb.norm1.weight)
        _copy_attn(pb.mixer, jb.mixer) if pb.use_swa else _copy_kda(pb.mixer, jb.mixer)
        jb.norm2.weight[...] = _t2j(pb.norm2.weight)
        _copy_swiglu(pb.ffn, jb.ffn)
    jax_model.chunker.pre_core_norm.weight[...] = _t2j(pt_model.chunker.pre_core_norm.weight)
    _copy_linear_t(pt_model.chunker.enc_to_core, jax_model.chunker.enc_to_core_w)
    _copy_linear_t(pt_model.chunker.core_to_dec, jax_model.chunker.core_to_dec_w)
    _copy_linear_t(pt_model.chunker.res_proj, jax_model.chunker.res_proj_w)
    jax_model.slow_prior_norm.weight[...] = _t2j(pt_model.slow_prior[0].weight)
    _copy_linear_t(pt_model.slow_prior[1], jax_model.slow_prior_w1)
    _copy_linear_t(pt_model.slow_prior[3], jax_model.slow_prior_w2)
    jax_model.world_head.norm.weight[...] = _t2j(pt_model.world_head.norm.weight)
    for ph, jw1, jw2 in zip(pt_model.world_head.heads, jax_model.world_head.w1_list, jax_model.world_head.w2_list):
        _copy_linear_t(ph[0], jw1)
        _copy_linear_t(ph[2], jw2)
    _copy_linear_t(pt_model.lane_init_proj, jax_model.lane_init_w)
    for pl, jl in zip(pt_model.core_layers, jax_model.core_layers):
        _copy_adaln(pl.attn_adaln, jl.attn_adaln)
        _copy_attn(pl.attn, jl.attn)
        _copy_adaln(pl.mem_adaln, jl.mem_adaln)
        _copy_adaln(pl.moe_adaln, jl.moe_adaln)
        _copy_moe(pl.moe, jl.moe)
        if pl.mhc_attn is not None:
            _copy_mhc(pl.mhc_attn, jl.mhc_attn)
            _copy_mhc(pl.mhc_mem, jl.mhc_mem)
            _copy_mhc(pl.mhc_moe, jl.mhc_moe)
    _copy_linear_t(pt_model.lane_readout, jax_model.lane_readout_w)
    jax_model.core_out_norm.weight[...] = _t2j(pt_model.core_out_norm.weight)
    jax_model.depth_router.thresholds[...] = _t2j(pt_model.depth_router.thresholds)
    if pt_model.fast_pool is not None and jax_model.fast_pool is not None:
        _copy_ulacet(pt_model.fast_pool, jax_model.fast_pool)
    for pb, jb in zip(pt_model.dec_blocks, jax_model.dec_blocks):
        jb.norm1.weight[...] = _t2j(pb.norm1.weight)
        _copy_attn(pb.mixer, jb.mixer) if pb.use_swa else _copy_kda(pb.mixer, jb.mixer)
        jb.norm2.weight[...] = _t2j(pb.norm2.weight)
        _copy_swiglu(pb.ffn, jb.ffn)
    jax_model.final_norm.weight[...] = _t2j(pt_model.final_norm.weight)


# ===========================================================================
# 1. Pure JAX / TPU Integrity Tests (Run Everywhere — Zero PyTorch Needed)
# ===========================================================================

def test_zero_torch_import_in_jax_package():
    """Verify `continuum4_jax` never imports PyTorch (clean pure-JAX TPU runtime)."""
    root = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {root!r}); "
        "import continuum4_jax, continuum4_jax.data_np; "
        "assert 'torch' not in sys.modules, 'Unexpected torch import!'"
    )
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_jax_kda_chunkwise_matches_recurrent():
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    B, H, T, Dk, Dv = 2, 3, 53, 16, 16
    q = jax.random.normal(k1, (B, H, T, Dk))
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    k = jax.random.normal(k2, (B, H, T, Dk))
    k = k / jnp.linalg.norm(k, axis=-1, keepdims=True)
    v = jax.random.normal(k3, (B, H, T, Dv))
    la = jnp.maximum(jax.nn.log_sigmoid(jax.random.normal(k4, (B, H, T, Dk)) * 0.5 + 2.5), -8.0 / 16.0)
    beta = jax.nn.sigmoid(jax.random.normal(k5, (B, H, T)))

    o_ref, s_ref = jax_kda_ref(q, k, v, la, beta)
    o_chk, s_chk = jax_kda_chunkwise(q, k, v, la, beta, chunk_size=16)
    assert np.allclose(np.asarray(o_chk), np.asarray(o_ref), atol=2e-4, rtol=2e-4)
    assert np.allclose(np.asarray(s_chk), np.asarray(s_ref), atol=2e-4, rtol=2e-4)


def test_jax_sinkhorn_and_muon_bounds():
    logits = jax.random.normal(jax.random.PRNGKey(1), (8, 4, 4)) * 3.0
    P = jax_sinkhorn(logits, n_iters=20)
    assert np.all(np.isfinite(np.asarray(P)))
    assert np.allclose(np.asarray(P.sum(-1)), 1.0, atol=5e-2)
    assert np.allclose(np.asarray(P.sum(-2)), 1.0, atol=5e-2)
    assert float(np.linalg.svd(np.asarray(P), compute_uv=False).max()) <= 1.01
    P_exact = jax_sinkhorn(logits, n_iters=150)
    assert np.allclose(np.asarray(P_exact.sum(-1)), 1.0, atol=1e-4)
    assert np.allclose(np.asarray(P_exact.sum(-2)), 1.0, atol=1e-4)
    assert float(np.linalg.svd(np.asarray(P_exact), compute_uv=False).max()) <= 1.0005

    # Regression test: zero matrix (empty MoE fast expert) MUST have finite zero gradient!
    g_zero = jax.grad(lambda z: jnp.sum(jax_ns5(z, steps=5)))(jnp.zeros((1, 1, 8, 8), dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g_zero)))

    for shape in [(2, 4, 16, 32), (2, 4, 32, 16)]:
        O = jax_ns5(jax.random.normal(jax.random.PRNGKey(2), shape), steps=5)
        sv = np.linalg.svd(np.asarray(O), compute_uv=False)
        assert sv.max() < 1.5 and sv.min() > 0.3


@pytest.mark.parametrize("phase,mode,all_attn", [(1, "none", False), (1, "none", True), (1, "fixed_stride", False), (2, "none", False), (3, "none", False)])
def test_jax_strict_causality_c4(phase: int, mode: str, all_attn: bool):
    cfg = c4_jax_tiny(
        phase=phase, chunking_mode=mode, codec_all_attn=all_attn,
        max_seq_len=64, fast_chunk_concepts=8, use_ulacet_memory=(phase >= 3),
        fast_deep_write=(phase >= 3),
    )
    m = Continuum4JaxModel(cfg, rngs=nnx.Rngs(10 + phase))
    rng = np.random.default_rng(100 + phase)
    x1 = rng.integers(1, cfg.vocab_size, size=(2, 32), dtype=np.int32)
    x2 = x1.copy()
    t_cut = 15
    x2[:, t_cut + 1 :] = rng.integers(1, cfg.vocab_size, size=(2, 32 - (t_cut + 1)), dtype=np.int32)

    o1 = np.asarray(m(jnp.asarray(x1), training=False)["logits"])
    o2 = np.asarray(m(jnp.asarray(x2), training=False)["logits"])
    diff = float(np.abs(o1[:, : t_cut + 1] - o2[:, : t_cut + 1]).max())
    assert diff < 1e-4, f"JAX causality leak phase={phase} mode={mode}: max_diff={diff}"


@pytest.mark.parametrize("arch", ["transformer_moe", "kda_moe"])
def test_jax_strict_causality_baselines(arch: str):
    cfg = baseline_jax_micro(arch=arch, vocab_size=256, max_seq_len=64, compute_dtype="float32", d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=96)
    m = BaselineMoEJaxModel(cfg, rngs=nnx.Rngs(20))
    rng = np.random.default_rng(20)
    x1 = rng.integers(1, 256, size=(2, 32), dtype=np.int32)
    x2 = x1.copy()
    x2[:, 16:] = rng.integers(1, 256, size=(2, 16), dtype=np.int32)
    o1 = np.asarray(m(jnp.asarray(x1))["logits"])
    o2 = np.asarray(m(jnp.asarray(x2))["logits"])
    assert float(np.abs(o1[:, :16] - o2[:, :16]).max()) < 1e-4


@pytest.mark.parametrize("grad_accum", [1, 2])
def test_jax_bfloat16_jit_train_step_and_primal_dual(grad_accum: int):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments_jax"))
    from tpu_common import make_lm_train_step, make_tx

    cfg = c4_jax_tiny(phase=3, compute_dtype="bfloat16", max_seq_len=32, fast_chunk_concepts=8, use_ulacet_memory=True)
    m = Continuum4JaxModel(cfg, rngs=nnx.Rngs(7))
    gd, params, bufs = nnx.split(m, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=10, base_lr=1e-3)
    opt_state = tx.init(params)
    step_fn = make_lm_train_step(gd, tx, grad_accum=grad_accum)

    x = jnp.asarray(np.random.default_rng(1).integers(1, 256, size=(grad_accum, 2, 16), dtype=np.int32))
    y = jnp.asarray(np.random.default_rng(2).integers(1, 256, size=(grad_accum, 2, 16), dtype=np.int32))
    p2, b2, _, (ce, sig, wl) = step_fn(params, bufs, opt_state, x, y, jax.random.PRNGKey(0))
    assert np.isfinite(float(ce)) and np.isfinite(float(sig)) and np.isfinite(float(wl))
    # Verify primal-dual buffers updated cleanly out-of-graph
    m2 = nnx.merge(gd, p2, b2)
    assert "moe_load_cv" in m2.buffer_metrics_host()
    assert "fast_load_cv" in m2.buffer_metrics_host()


def test_data_np_disjoint_windows_cache_and_ruler(tmp_path):
    arr = np.arange(500, dtype=np.int32)
    cp = tmp_path / "shard.npy"
    np.save(cp, arr)
    rb = RealTextBatcher(max_cached_tokens=500, seq_len=16, seed=42, cache_path=str(cp))
    assert rb._n_win == 31
    starts = []
    for _ in range(7):
        xb, yb = rb.next_batch(4)
        assert (yb == xb + 1).all()
        starts.extend(xb[:, 0].tolist())
    assert len(set(starts)) == 28
    rb.reset_rng(42)
    assert rb.next_batch(4)[0][:, 0].tolist() == starts[:4]

    gen = MultiChunkRulerGenerator(vocab_size=256, seq_len=128, n_keys=32, n_values=32, needles_per_zone=2, seed=7)
    assert abs(gen.bag_of_values_ceiling_pct() - 15.234375) < 1e-6
    _, y_sq, ap_sq, _, sv_sq = gen.next_batch(6, single_query_only=True, return_seen_vals=True)
    assert ap_sq.shape == (6, 1) and ((y_sq != -100).sum(axis=1) == 1).all()
    for b in range(6):
        assert int(y_sq[b, ap_sq[b, 0]]) in sv_sq[b].tolist()


def test_jax_scripts_compile_and_v6e_mxu_alignment():
    exp_dir = Path(__file__).resolve().parents[1] / "experiments_jax"
    scripts = sorted(exp_dir.glob("*.py"))
    assert len(scripts) >= 7
    for s in scripts:
        py_compile.compile(str(s), doraise=True)

    # Verify Trillium 256x256 MXU dim alignment (config only, zero memory!)
    c4v = c4_jax_v6e_micro()
    bv = baseline_jax_v6e_micro()
    for val in (c4v.d_tok, c4v.d_model, c4v.moe_expert_dim, c4v.vocab_size, bv.d_model, bv.moe_expert_dim, bv.vocab_size):
        assert val % 256 == 0, f"v6e preset dim {val} is not a multiple of 256!"


# ===========================================================================
# 2. Exact Weight-by-Weight PyTorch <-> JAX FP32 Numerical Parity Tests
# ===========================================================================

def test_parity_moe_ragged_dot_vs_dense_vs_pytorch():
    torch = pytest.importorskip("torch")
    from continuum4.routing import AuxLossFreeMoE as PtMoE

    torch.manual_seed(11)
    pt = PtMoE(d_model=24, d_expert=32, n_routed_experts=4, n_shared_experts=1, top_k=2, bias_lr=0.05).train()
    j_rag = JaxMoE(d_model=24, d_expert=32, n_routed_experts=4, n_shared_experts=1, top_k=2, bias_lr=0.05, use_ragged_dot=True, rngs=nnx.Rngs(0))
    j_den = JaxMoE(d_model=24, d_expert=32, n_routed_experts=4, n_shared_experts=1, top_k=2, bias_lr=0.05, use_ragged_dot=False, rngs=nnx.Rngs(0))
    _copy_moe(pt, j_rag)
    _copy_moe(pt, j_den)

    x_pt = torch.randn(2, 10, 24, requires_grad=True)
    mask_pt = torch.ones(2, 10, dtype=torch.bool)
    mask_pt[1, 6:] = False

    y_pt = pt(x_pt, active_mask=mask_pt)
    y_pt.square().mean().backward()
    pt.update_load_balance_biases()

    x_j = _t2j(x_pt)
    mask_j = jnp.asarray(mask_pt.numpy())
    y_rag, c_rag, t_rag = j_rag(x_j, active_mask=mask_j)
    y_den, _, _ = j_den(x_j, active_mask=mask_j)
    assert np.allclose(np.asarray(y_rag), np.asarray(y_den), atol=1e-5)
    assert np.allclose(np.asarray(y_rag), y_pt.detach().numpy(), atol=1e-5)

    gx_j = jax.grad(lambda z: jnp.mean(jnp.square(j_rag(z, active_mask=mask_j)[0])))(x_j)
    assert np.allclose(np.asarray(gx_j), x_pt.grad.numpy(), atol=1e-5)

    j_rag.apply_primal_dual(c_rag, t_rag)
    assert np.allclose(np.asarray(j_rag.expert_bias[...]), pt.expert_bias.numpy(), atol=1e-6)


def test_parity_mhc_kda_sigreg_ulacet_vs_pytorch():
    torch = pytest.importorskip("torch")
    from continuum4.memory import KDALinearAttention as PtKDA, ULaCETMemoryPool as PtULaCET
    from continuum4.mhc import MHCStreamMixer as PtMHC
    from continuum4.sigreg import SIGRegLoss as PtSIGReg, compute_collapse_diagnostics

    torch.manual_seed(22)
    # 1. mHC (even + odd loop for slow-lane mask!)
    pt_mhc = PtMHC(d_model=24, n_lanes=4, sinkhorn_iters=12, slow_lane_stride=2)
    j_mhc = JaxMHC(d_model=24, n_lanes=4, sinkhorn_iters=12, slow_lane_stride=2, rngs=nnx.Rngs(0))
    _copy_mhc(pt_mhc, j_mhc)
    lanes_pt = torch.randn(2, 6, 4, 24)
    delta_pt = torch.randn(2, 6, 24)
    for lidx in (0, 1):
        hp, ho, hr = pt_mhc.compute_maps(lanes_pt, loop_idx=lidx)
        out_pt = pt_mhc.write(lanes_pt, delta_pt, ho, hr)
        jhp, jho, jhr = j_mhc.compute_maps(_t2j(lanes_pt), loop_idx=lidx)
        out_j = j_mhc.write(_t2j(lanes_pt), _t2j(delta_pt), jho, jhr)
        assert np.allclose(np.asarray(jhp), hp.detach().numpy(), atol=1e-5)
        assert np.allclose(np.asarray(out_j), out_pt.detach().numpy(), atol=1e-5)

    # 2. KDALinearAttention
    pt_kda = PtKDA(d_model=32, n_heads=4, chunk_size=16)
    j_kda = JaxKDA(d_model=32, n_heads=4, chunk_size=16, rngs=nnx.Rngs(0))
    _copy_kda(pt_kda, j_kda)
    xk = torch.randn(2, 24, 32)
    ok_pt, sk_pt = pt_kda(xk)
    ok_j, sk_j = j_kda(_t2j(xk))
    assert np.allclose(np.asarray(ok_j), ok_pt.detach().numpy(), atol=2e-4)
    assert np.allclose(np.asarray(sk_j), sk_pt.detach().numpy(), atol=2e-4)

    # 3. SIGReg (shared slice matrix u) + collapse diagnostics
    z_pt = torch.randn(64, 24)
    diag_pt = compute_collapse_diagnostics(z_pt)
    diag_j = compute_collapse_diagnostics_np(z_pt.numpy())
    assert abs(diag_pt["effective_rank_ratio"] - diag_j["effective_rank_ratio"]) < 1e-4
    assert abs(diag_pt["off_diag_cov_rms"] - diag_j["off_diag_cov_rms"]) < 1e-5

    # Exact Epps-Pulley check with shared u
    u_pt = torch.randn(32, 24)
    u_pt = u_pt / u_pt.norm(dim=-1, keepdim=True)
    j_sr = JaxSIGReg(num_slices=32, num_knots=16, max_ep_samples=4096)
    l_j = float(j_sr(_t2j(z_pt), jax.random.PRNGKey(0), u_override=_t2j(u_pt)))
    pt_sr = PtSIGReg(num_slices=32, num_knots=16)
    proj = u_pt @ z_pt.T
    ang = proj.unsqueeze(-1) * pt_sr.t_nodes.view(1, 1, -1)
    ep = (((ang.cos().mean(1) - pt_sr.target_cf) ** 2 + ang.sin().mean(1) ** 2) * pt_sr.quad_weights).sum(-1).mean()
    c = z_pt - z_pt.mean(0, keepdim=True)
    vl = (torch.sqrt(c.square().mean(0) + 1e-4) - 1.0).square().mean() + z_pt.mean(0).square().mean()
    cov = (c.T @ c) / 63.0
    cl = (cov - torch.diag(torch.diagonal(cov))).square().sum() / 24.0
    assert abs(l_j - float((ep + vl + 0.25 * cl).item())) < 1e-5

    # 4. Stage-2 ULaCETMemoryPool (read + update_chunk)
    pt_u = PtULaCET(d_model=24, n_experts=4, top_k=2, rank=8, muon_steps=5).eval()
    j_u = JaxULaCET(d_model=24, n_experts=4, top_k=2, rank=8, muon_steps=5, rngs=nnx.Rngs(0))
    _copy_ulacet(pt_u, j_u)
    st_pt = pt_u.init_state(2, torch.device("cpu"), torch.float32)
    st_j = j_u.init_state(2, jnp.float32)
    xu = torch.randn(2, 8, 24)
    tu = torch.randn(2, 8, 24)
    sw = torch.ones(2, 8)
    r_pt = pt_u.read(xu, st_pt)
    r_j, _, _ = j_u.read(_t2j(xu), st_j)
    assert np.allclose(np.asarray(r_j), r_pt.detach().numpy(), atol=1e-4)
    st_pt2, _ = pt_u.update_chunk(xu, tu, sw, st_pt)
    st_j2, _, _ = j_u.update_chunk(_t2j(xu), _t2j(tu), _t2j(sw), st_j)
    assert np.allclose(np.asarray(st_j2.w_down), st_pt2.w_down.detach().numpy(), atol=2e-4)
    assert np.allclose(np.asarray(st_j2.w_up), st_pt2.w_up.detach().numpy(), atol=2e-4)
    assert np.allclose(np.asarray(st_j2.fisher_down), st_pt2.fisher_down.detach().numpy(), atol=1e-4)


@pytest.mark.parametrize("arch", ["transformer_moe", "kda_moe"])
def test_parity_full_baselines_and_chunked_ce(arch: str):
    torch = pytest.importorskip("torch")
    from continuum4.config import baseline_micro
    from continuum4.diagnostics import count_parameters
    from continuum4.model import BaselineMoEModel

    torch.manual_seed(33)
    kw = dict(arch=arch, vocab_size=128, max_seq_len=48, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=48, kda_chunk_size=16)
    pt_m = BaselineMoEModel(baseline_micro(**kw)).eval()
    j_m = BaselineMoEJaxModel(baseline_jax_micro(compute_dtype="float32", ce_chunk_tokens=19, **kw), rngs=nnx.Rngs(0))
    _copy_baseline(pt_m, j_m)
    assert count_parameters(pt_m) == count_parameters_jax(j_m)

    x_pt = torch.randint(0, 128, (2, 24))
    y_pt = torch.randint(0, 128, (2, 24))
    y_pt[0, :5] = -100

    out_pt = pt_m(x_pt, targets=y_pt, need_logits=True)
    out_pt.loss.backward()

    x_j, y_j = jnp.asarray(x_pt.numpy()), jnp.asarray(y_pt.numpy())
    out_j_full = j_m(x_j, y_j, need_logits=True)
    out_j_chk = j_m(x_j, y_j, need_logits=False)
    assert np.allclose(np.asarray(out_j_full["logits"]), out_pt.logits.detach().numpy(), atol=3e-4)
    assert abs(float(out_j_full["loss"]) - float(out_pt.loss.item())) < 1e-4
    assert abs(float(out_j_chk["loss"]) - float(out_pt.loss.item())) < 1e-4

    gd, params, bufs = nnx.split(j_m, nnx.Param, BufferState)
    grads = jax.jit(jax.grad(lambda p: nnx.merge(gd, p, bufs)(x_j, y_j, need_logits=False)["loss"]))(params)
    assert np.allclose(np.asarray(grads["tok_emb"][...]), pt_m.tok_emb.weight.grad.numpy(), atol=3e-4)


@pytest.mark.parametrize(
    "phase,lane_split,surprise_only,deep_write",
    [
        (1, False, False, False),
        (2, True, False, False),
        (3, False, False, False),
        (3, False, False, True),
        (3, False, True, False),
    ],
)
def test_parity_full_continuum4_all_phases(phase: int, lane_split: bool, surprise_only: bool, deep_write: bool):
    torch = pytest.importorskip("torch")
    from continuum4.config import c4_tiny
    from continuum4.diagnostics import count_parameters
    from continuum4.model import Continuum4Model

    torch.manual_seed(44 + phase)
    shared = dict(
        vocab_size=128, max_seq_len=48, pad_token_id=0,
        phase=phase, chunking_mode="none",
        d_tok=32, n_codec_enc_layers=2, n_codec_dec_layers=2, codec_n_heads=4, codec_swa_window=16, kda_chunk_size=16,
        d_model=48, n_core_layers=1, n_heads=4, n_kv_heads=2, max_loops=2,
        n_shared_experts=1, n_routed_experts=4, moe_top_k=2, moe_expert_dim=64,
        use_sigreg=False,  # tested with exact shared `u` above; keep deterministic here
        use_world_model=True, sigreg_on_world_lane=lane_split,
        use_ulacet_memory=(phase >= 3), fast_chunk_concepts=8, n_fast_experts=4, fast_top_k=2, fast_rank=8,
        fast_write_surprise_only=surprise_only, fast_deep_write=deep_write,
        depth_routing_mode="predictive_gap", trm_detached_loops=True,
    )
    pt_m = Continuum4Model(c4_tiny(use_engram=False, use_dynamic_chunking=False, **shared)).train()
    j_m = Continuum4JaxModel(c4_jax_tiny(compute_dtype="float32", **shared), rngs=nnx.Rngs(0))
    _copy_c4(pt_m, j_m)
    assert count_parameters(pt_m) == count_parameters_jax(j_m)

    # T=24 is divisible by fast_chunk_concepts=8 -> exercises `jax.lax.scan` chunk loop in Phase 3!
    x_pt = torch.randint(1, 128, (2, 24))
    y_pt = torch.randint(1, 128, (2, 24))
    out_pt = pt_m(x_pt, targets=y_pt, return_diagnostics=True, need_logits=True)
    out_pt.loss.backward()

    x_j, y_j = jnp.asarray(x_pt.numpy()), jnp.asarray(y_pt.numpy())
    out_j = j_m(x_j, y_j, training=True, need_logits=True, return_diag_tensors=True)
    assert np.allclose(np.asarray(out_j["logits"]), out_pt.logits.detach().numpy(), atol=5e-4)
    assert abs(float(out_j["loss"]) - float(out_pt.loss.item())) < 3e-4
    assert abs(float(out_j["ce_loss"]) - float(out_pt.ce_loss.item())) < 3e-4
    assert abs(float(out_j["world_r2_h1"]) - out_pt.metrics["world_r2_h1"]) < 2e-3

    gd, params, bufs = nnx.split(j_m, nnx.Param, BufferState)
    grads = jax.jit(jax.grad(lambda p: nnx.merge(gd, p, bufs)(x_j, y_j, training=True, need_logits=False)["loss"]))(params)
    assert np.allclose(np.asarray(grads["tok_emb"][...]), pt_m.tok_emb.weight.grad.numpy(), atol=5e-4)
    if phase >= 3:
        assert float(jnp.abs(grads["fast_pool"]["w_up_0"][...]).sum()) > 0.0
        assert np.allclose(
            np.asarray(grads["fast_pool"]["w_up_0"][...]),
            pt_m.fast_pool.w_up_0.grad.numpy(),
            atol=5e-4,
        )
