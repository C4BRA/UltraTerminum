"""Experiment 4 (JAX/TPU — Final Integration Showdown): Pruned C4v4 Progressive Awakening.

Runs `Baseline-Transformer-MoE`, `Baseline-KDA-MoE`, and pruned `Continuum-4-v4` (awakening
smoothly across `phase_override = 1 -> 2 -> 3` up to `--max-phase`, reusing exact weights &
Optax AdamW state across phases!) on strictly non-overlapping `FineWeb-Edu` windows.

Usage on Colab TPU v6e-1:
    python experiments_jax/exp4_integration_showdown.py --preset v6e_micro --dataset fineweb_edu --steps 1800 --batch-size 64 --max-phase 2 --max-loops 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
from continuum4_jax.data_np import make_text_batchers_np
from tpu_common import (
    evaluate_lm_jax,
    get_peak_hbm_mb,
    get_tpu_hardware_info,
    make_data_sharding,
    make_lm_eval_step,
    make_lm_train_step,
    make_tx,
    reset_batcher_rng,
    save_result_summary,
    train_language_model_jax,
)


def train_progressive_jax(
    model: Continuum4JaxModel,
    train_batcher,
    val_batcher,
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    eval_batches: int,
    max_phase: int,
    seed: int,
) -> Dict[str, Any]:
    mesh, rep, sharded_2d = make_data_sharding()
    sharded_3d = NamedSharding(mesh, P(None, "data", None))
    p_info = count_parameters_jax(model)

    graphdef, params, buffers = nnx.split(model, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=total_steps, base_lr=lr, weight_decay=0.1, warmup_steps=max(20, total_steps // 12))
    opt_state = tx.init(params)
    params, buffers, opt_state = jax.device_put(params, rep), jax.device_put(buffers, rep), jax.device_put(opt_state, rep)

    p1_end = int(total_steps * 0.40) if max_phase >= 2 else total_steps
    p2_end = int(total_steps * 0.70) if max_phase >= 3 else total_steps
    eval_every = max(total_steps // 6, 1)

    train_fns: Dict[int, Any] = {}
    eval_fns: Dict[int, Any] = {}
    cur_phase = 0
    compile_sec = 0.0
    train_elapsed = 0.0
    steady_tok = 0
    total_tok = 0
    history: List[Dict[str, Any]] = []
    rng = jax.random.PRNGKey(seed)
    t_seg = time.perf_counter()

    fast_mb_p3 = (
        model.fast_pool.init_state(1, model.compute_dtype).bytes_per_sequence() / (1024.0 * 1024.0)
        if model.fast_pool is not None else 0.0
    )

    for step in range(total_steps):
        ph = 1 if step < p1_end else (2 if step < p2_end else 3)
        just_switched = ph != cur_phase
        if just_switched:
            cur_phase = ph
            if ph not in train_fns:
                train_fns[ph] = make_lm_train_step(graphdef, tx, grad_accum=grad_accum, phase_override=ph)
                eval_fns[ph] = make_lm_eval_step(graphdef, phase_override=ph)
            print(f"\n>>> [Continuum-4-v4] AWAKENING PHASE {ph} at step {step+1}/{total_steps} <<<")

        rng, sk = jax.random.split(rng)
        xs, ys = zip(*(train_batcher.next_batch(batch_size) for _ in range(grad_accum)))
        xm = jax.device_put(np.stack(xs, axis=0), sharded_3d)
        ym = jax.device_put(np.stack(ys, axis=0), sharded_3d)
        st_tok = int(xm.size)
        total_tok += st_tok

        if just_switched:
            tc = time.perf_counter()
            params, buffers, opt_state, (ce, sig, wl) = train_fns[ph](params, buffers, opt_state, xm, ym, sk)
            jax.block_until_ready(ce)
            dc = time.perf_counter() - tc
            compile_sec += dc
            print(f"[Continuum-4-v4 | P{ph}] XLA compiled in {dc:.1f}s")
            t_seg = time.perf_counter()
        else:
            params, buffers, opt_state, (ce, sig, wl) = train_fns[ph](params, buffers, opt_state, xm, ym, sk)
            steady_tok += st_tok

        if ((step + 1) % eval_every == 0) or (step == total_steps - 1):
            jax.block_until_ready(ce)
            if not just_switched:
                train_elapsed += time.perf_counter() - t_seg
            m_host = nnx.merge(graphdef, params, buffers)
            b_stats = m_host.buffer_metrics_host(eff_phase=ph)
            val_m = evaluate_lm_jax(
                eval_fns[ph], params, buffers, val_batcher, batch_size=batch_size,
                n_batches=eval_batches, sharded_2d=sharded_2d,
                compression_ratio=float(model.chunker.stride),
                fast_state_mb=(fast_mb_p3 if ph >= 3 else 0.0),
            )
            tps = steady_tok / max(train_elapsed, 1e-6) if steady_tok > 0 else total_tok / max(compile_sec, 1e-6)
            rec = {
                "step": step + 1, "phase": ph, "tokens_seen": total_tok,
                "elapsed_sec": round(train_elapsed, 2),
                "train_ce": round(float(ce), 4),
                "val_ce": round(val_m["val_ce"], 4),
                "val_ppl": round(val_m["val_ppl"], 3),
                "tok_per_sec": round(tps, 1),
                **{k: round(v, 4) for k, v in b_stats.items()},
                **{k: round(v, 4) for k, v in val_m.items() if k not in ("val_ce", "val_ppl")},
            }
            history.append(rec)
            print(
                f"[Continuum-4-v4 | P{ph}] step {step+1}/{total_steps} ({train_elapsed:.0f}s) | "
                f"val_ppl={rec['val_ppl']:.2f} | tok/s={rec['tok_per_sec']:.0f} | "
                f"rank={rec.get('effective_rank_ratio', 0):.3f} | r2={rec.get('world_r2_h1', 0):.3f} | "
                f"cv={rec.get('moe_load_cv', 0):.3f} | state={rec.get('fast_state_mb_per_seq', 0):.2f}MB"
            )
            t_seg = time.perf_counter()

    return {
        "label": "Continuum-4-v4",
        "params": p_info,
        "compile_sec": round(compile_sec, 2),
        "elapsed_sec": round(train_elapsed, 2),
        "avg_tok_per_sec": round(steady_tok / max(train_elapsed, 1e-6), 1) if steady_tok > 0 else 0.0,
        "peak_hbm_mb": get_peak_hbm_mb(),
        "final": history[-1] if history else {},
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX Exp 4: Final Pruned C4v4 Integration Showdown")
    parser.add_argument("--preset", choices=["tiny", "micro", "v6e_micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=55_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--max-phase", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--max-loops", type=int, default=2)
    parser.add_argument("--depth-mode", choices=["uniform", "predictive_gap", "learned_mor"], default="uniform")
    parser.add_argument("--fast-chunk-concepts", type=int, default=128)
    parser.add_argument("--sigreg-weight", type=float, default=0.03)
    parser.add_argument("--world-weight", type=float, default=0.15)
    parser.add_argument("--no-mhc", action="store_true")
    parser.add_argument("--lane-split", action="store_true")
    parser.add_argument("--deep-write", action="store_true")
    parser.add_argument("--gap-write", action="store_true", help="Use GAP residual write instead of FullTarget")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp4_showdown.json")
    args = parser.parse_args()

    hw = get_tpu_hardware_info()
    if hw["backend"] == "cpu" and args.preset == "tiny":
        args.dtype = "float32"

    vocab_size = 256 if args.dataset == "synthetic" else (50432 if args.preset == "v6e_micro" else 50257)
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm + args.seq_len + 1)

    train_b, val_b = make_text_batchers_np(
        dataset=args.dataset, seq_len=args.seq_len, vocab_size=vocab_size,
        train_tokens=cached_req, val_tokens=args.val_tokens, seed=args.seed,
        cache_dir=(args.cache_dir.strip() or None),
    )

    c4_kw = dict(
        vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype,
        phase=1, use_mhc=not args.no_mhc, max_loops=args.max_loops,
        depth_routing_mode=args.depth_mode,
        trm_detached_loops=(args.max_loops >= 4),
        use_ulacet_memory=(args.max_phase >= 3),
        fast_chunk_concepts=args.fast_chunk_concepts,
        fast_write_surprise_only=args.gap_write,
        fast_deep_write=args.deep_write,
        use_sigreg=(args.sigreg_weight > 0.0),
        use_world_model=(args.world_weight > 0.0),
        sigreg_loss_weight=args.sigreg_weight,
        world_loss_weight=args.world_weight,
        sigreg_on_world_lane=args.lane_split,
    )
    if args.preset == "tiny":
        tf_cfg = baseline_jax_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        kda_cfg = baseline_jax_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        c4_cfg = c4_jax_tiny(**c4_kw)
    elif args.preset == "v6e_micro":
        tf_cfg = baseline_jax_v6e_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_cfg = baseline_jax_v6e_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        c4_cfg = c4_jax_v6e_micro(**c4_kw)
    else:
        tf_cfg = baseline_jax_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_cfg = baseline_jax_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        c4_cfg = c4_jax_micro_v4(**c4_kw)

    skip = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for bname, bcfg in [("Baseline-Transformer-MoE", tf_cfg), ("Baseline-KDA-MoE", kda_cfg)]:
        if bname in skip:
            continue
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)
        m = BaselineMoEJaxModel(bcfg, rngs=nnx.Rngs(args.seed))
        pi = count_parameters_jax(m)
        r = train_language_model_jax(
            m, train_b, val_b, steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, eval_every=max(args.steps // 6, 1),
            eval_batches=args.eval_batches, seed=args.seed, label=bname,
        )
        r["params"] = pi
        results[bname] = r
        del m
        jax.clear_caches()

    if "Continuum-4-v4" not in skip:
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)
        c4m = Continuum4JaxModel(c4_cfg, rngs=nnx.Rngs(args.seed))
        results["Continuum-4-v4"] = train_progressive_jax(
            c4m, train_b, val_b, total_steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, eval_batches=args.eval_batches,
            max_phase=args.max_phase, seed=args.seed,
        )
        del c4m
        jax.clear_caches()

    verdict: Dict[str, Any] = {"test": "JAX_Exp4_Integration_Showdown"}
    if "Continuum-4-v4" in results:
        cf = results["Continuum-4-v4"]["final"]
        cppl = cf["val_ppl"]
        ctps = results["Continuum-4-v4"]["avg_tok_per_sec"]
        verdict.update({
            "c4_val_ppl": cppl,
            "c4_eff_rank_ratio": cf.get("effective_rank_ratio"),
            "c4_world_r2_h1": cf.get("world_r2_h1"),
            "c4_moe_load_cv": cf.get("moe_load_cv"),
        })
        for bn, sh in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bn in results:
                bp = results[bn]["final"]["val_ppl"]
                verdict[f"ppl_delta_vs_{sh}_pct"] = round(100.0 * (cppl - bp) / max(bp, 1e-6), 2)
                verdict[f"speed_ratio_vs_{sh}"] = round(ctps / max(results[bn]["avg_tok_per_sec"], 1e-6), 3)

    save_result_summary({
        "experiment": "JAX_Exp4_Integration_Showdown",
        "hardware": hw,
        "config": vars(args),
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"], "compile_sec": v["compile_sec"],
                "elapsed_sec": v["elapsed_sec"], "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_hbm_mb": v["peak_hbm_mb"], "final": v["final"],
                "history": v["history"],
            }
            for k, v in results.items()
        },
    }, args.out)


if __name__ == "__main__":
    main()
