"""Experiment 0 (JAX/TPU): Fast TPU v6e/v5e Speed, Compile Time, HBM & `ragged_dot` Audit.

Benchmarks synthetic-token forward + backward + donated Optax AdamW across both baselines
and pruned `C4v4` (`K=1`, `K=2`, `K=4`, and Stage-2 Phase-3 `uLaCET`) with ZERO downloads.
Supports both exact PyTorch-matched `micro` AND 256-MXU-aligned `v6e_micro` presets!

Usage on Colab TPU v6e-1:
    python experiments_jax/exp0_tpu_speed.py --preset micro --batch-size 64 --seq-len 512
    python experiments_jax/exp0_tpu_speed.py --preset v6e_micro --batch-size 64 --seq-len 512
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec as P

from continuum4_jax import (
    BaselineMoEJaxModel,
    BufferState,
    Continuum4JaxModel,
    baseline_jax_micro,
    baseline_jax_v6e_micro,
    c4_jax_micro_v4,
    c4_jax_tiny,
    c4_jax_v6e_micro,
    count_parameters_jax,
)
from tpu_common import (
    get_peak_hbm_mb,
    get_tpu_hardware_info,
    make_data_sharding,
    make_lm_train_step,
    make_tx,
    save_result_summary,
)


def benchmark_arm(
    name: str,
    model: nnx.Module,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    timed_steps: int,
) -> Dict[str, Any]:
    mesh, rep, _ = make_data_sharding()
    sharded_3d = NamedSharding(mesh, P(None, "data", None))
    params_info = count_parameters_jax(model)

    graphdef, params, buffers = nnx.split(model, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=timed_steps + 5, base_lr=5e-4)
    opt_state = tx.init(params)
    params = jax.device_put(params, rep)
    buffers = jax.device_put(buffers, rep)
    opt_state = jax.device_put(opt_state, rep)

    step_fn = make_lm_train_step(graphdef, tx, grad_accum=1)
    rng_np = np.random.default_rng(42)
    x = jax.device_put(rng_np.integers(0, vocab_size, size=(1, batch_size, seq_len), dtype=np.int32), sharded_3d)
    y = jax.device_put(rng_np.integers(0, vocab_size, size=(1, batch_size, seq_len), dtype=np.int32), sharded_3d)

    # 1. XLA compilation + warmup step
    t_c = time.perf_counter()
    params, buffers, opt_state, (ce, _, _) = step_fn(params, buffers, opt_state, x, y, jax.random.PRNGKey(0))
    jax.block_until_ready(ce)
    compile_sec = time.perf_counter() - t_c

    # 1 extra steady warmup step
    params, buffers, opt_state, (ce, _, _) = step_fn(params, buffers, opt_state, x, y, jax.random.PRNGKey(1))
    jax.block_until_ready(ce)

    # 2. Steady-state timed steps (async XLA pipeline overlap)
    t0 = time.perf_counter()
    for i in range(max(timed_steps, 1)):
        params, buffers, opt_state, (ce, _, _) = step_fn(params, buffers, opt_state, x, y, jax.random.PRNGKey(10 + i))
    jax.block_until_ready(ce)
    elapsed = time.perf_counter() - t0

    tot_tok = batch_size * seq_len * max(timed_steps, 1)
    tok_s = tot_tok / max(elapsed, 1e-6)
    ms_step = 1000.0 * elapsed / max(timed_steps, 1)
    # Approximate 6 * N_active * tok/s dense-equivalent FLOP/s
    approx_tflops = (6.0 * params_info["active_neural_params"] * tok_s) / 1e12

    moe_list = [l.moe for l in model.core_layers] if isinstance(model, Continuum4JaxModel) else [b.moe for b in model.blocks]
    rag_ok = sum(1 for m in moe_list if m.use_ragged_dot)

    rec = {
        "params": params_info,
        "compile_sec": round(compile_sec, 2),
        "timed_sec": round(elapsed, 3),
        "ms_per_step": round(ms_step, 2),
        "tok_per_sec": round(tok_s, 1),
        "approx_active_tflops": round(approx_tflops, 2),
        "peak_hbm_mb": get_peak_hbm_mb(),
        "ragged_dot_layers": f"{rag_ok}/{len(moe_list)}",
        "ragged_dot_active": rag_ok == len(moe_list) and len(moe_list) > 0,
    }
    print(
        f"[{name:26s}] compile={rec['compile_sec']:5.1f}s | {rec['tok_per_sec']:9,.0f} tok/s | "
        f"{rec['ms_per_step']:6.1f} ms/step | ~{rec['approx_active_tflops']:5.1f} TF/s | "
        f"HBM={rec['peak_hbm_mb']:7.0f} MB | ragged_dot={rec['ragged_dot_layers']}"
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 0 (JAX/TPU): Speed, HBM & ragged_dot Audit")
    parser.add_argument("--preset", choices=["tiny", "micro", "v6e_micro"], default="micro")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--timed-steps", type=int, default=15)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp0_tpu_speed.json")
    args = parser.parse_args()

    hw = get_tpu_hardware_info()
    if hw["backend"] == "cpu" and args.preset == "tiny":
        args.dtype = "float32"
    print(f"Hardware: {hw}")

    if args.preset == "tiny":
        vocab_size = 256
        tf_c = baseline_jax_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        kda_c = baseline_jax_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        mk = lambda **kw: c4_jax_tiny(vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, **kw)
    elif args.preset == "v6e_micro":
        vocab_size = 50432
        tf_c = baseline_jax_v6e_micro("transformer_moe", max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_c = baseline_jax_v6e_micro("kda_moe", max_seq_len=args.seq_len, compute_dtype=args.dtype)
        mk = lambda **kw: c4_jax_v6e_micro(max_seq_len=args.seq_len, compute_dtype=args.dtype, **kw)
    else:
        vocab_size = 50257
        tf_c = baseline_jax_micro("transformer_moe", max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_c = baseline_jax_micro("kda_moe", max_seq_len=args.seq_len, compute_dtype=args.dtype)
        mk = lambda **kw: c4_jax_micro_v4(max_seq_len=args.seq_len, compute_dtype=args.dtype, **kw)

    fc_len = min(128, args.seq_len // 2) if args.seq_len >= 16 else args.seq_len
    specs = [
        ("Baseline-Transformer-MoE", lambda r: BaselineMoEJaxModel(tf_c, rngs=r)),
        ("Baseline-KDA-MoE", lambda r: BaselineMoEJaxModel(kda_c, rngs=r)),
        ("C4v4-NoChunk-K1-CE", lambda r: Continuum4JaxModel(mk(phase=1, use_sigreg=False, use_world_model=False, use_ulacet_memory=False), rngs=r)),
        ("C4v4-NoChunk-K1-SIGReg", lambda r: Continuum4JaxModel(mk(phase=1, use_sigreg=True, use_world_model=True, use_ulacet_memory=False), rngs=r)),
        ("C4v4-NoChunk-K2-Uniform", lambda r: Continuum4JaxModel(mk(phase=2, max_loops=2, depth_routing_mode="uniform", trm_detached_loops=False, use_sigreg=False, use_world_model=False, use_ulacet_memory=False), rngs=r)),
        ("C4v4-NoChunk-K4-Gap", lambda r: Continuum4JaxModel(mk(phase=2, max_loops=4, depth_routing_mode="predictive_gap", trm_detached_loops=True, use_sigreg=False, use_world_model=False, use_ulacet_memory=False), rngs=r)),
        ("C4v4-NoChunk-Phase3", lambda r: Continuum4JaxModel(mk(phase=3, max_loops=2, depth_routing_mode="uniform", use_ulacet_memory=True, fast_chunk_concepts=fc_len), rngs=r)),
    ]

    skip = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, fn in specs:
        if name in skip:
            continue
        m = fn(nnx.Rngs(42))
        results[name] = benchmark_arm(name, m, vocab_size, args.batch_size, args.seq_len, args.timed_steps)
        del m
        jax.clear_caches()

    summary = {
        "experiment": "JAX_Exp0_TPU_Speed_and_RaggedDot_Audit",
        "hardware": hw,
        "config": vars(args),
        "verdict": {
            "all_arms_ragged_dot_active": all(v["ragged_dot_active"] for v in results.values()) if results else None,
        },
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
