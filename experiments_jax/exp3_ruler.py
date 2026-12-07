"""Experiment 3 (JAX/TPU — Stage 2 Kill-Test C): Confound-Free Single-Query uLaCET-MoE RULER.

Evaluates BOTH dense 8-query AND strict single-query (`single_query_only=True`, zero prior
revealed answers) + `in_bag_rate` diagnostic across 5 arms (chunk loop uses `jax.lax.scan`!):
    1. FullAttn-UpperBound
    2. C4-NoFastMem
    3. C4-uLaCET-FullTarget
    4. C4-uLaCET-FullTarget-DeepWrite
    5. C4-uLaCET-GAP

Usage on Colab TPU v6e-1:
    python experiments_jax/exp3_ruler.py --preset reasoning --steps 1800 --batch-size 128 --seeds 42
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
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec as P

from continuum4_jax import (
    BufferState,
    Continuum4JaxModel,
    c4_jax_reasoning,
    c4_jax_tiny,
    count_parameters_jax,
)
from continuum4_jax.data_np import MultiChunkRulerGenerator
from tpu_common import (
    compute_mean_std,
    get_peak_hbm_mb,
    get_tpu_hardware_info,
    make_data_sharding,
    make_lm_train_step,
    make_tx,
    save_result_summary,
)


def _eval_seam(eval_fn, params, buffers, gen: MultiChunkRulerGenerator, batch_size: int, n_batches: int, sharded_2d, single_query_only: bool, state_mb: float) -> Dict[str, float]:
    correct_z = [0, 0, 0, 0]
    total_z = [0, 0, 0, 0]
    in_bag_hits = 0
    in_bag_tot = 0
    for i in range(n_batches):
        x, y, ans_pos, zones, seen_vals = gen.next_batch(batch_size, single_query_only=single_query_only, return_seen_vals=True)
        preds = np.asarray(eval_fn(
            params, buffers,
            jax.device_put(x, sharded_2d), jax.device_put(ans_pos, sharded_2d),
            jax.random.PRNGKey(8000 + i),
        ))
        b_idx = np.arange(x.shape[0])[:, None]
        gold = y[b_idx, ans_pos]
        hits = preds == gold
        in_bag = (preds[:, :, None] == seen_vals[:, None, :]).any(axis=-1)
        in_bag_hits += int(in_bag.sum())
        in_bag_tot += int(in_bag.size)
        for z in range(4):
            zm = zones == z
            correct_z[z] += int((hits & zm).sum())
            total_z[z] += int(zm.sum())

    prefix = "sq_" if single_query_only else ""
    res: Dict[str, float] = {}
    accs = []
    for z, zn in enumerate(gen.ZONE_NAMES):
        a = 100.0 * correct_z[z] / max(total_z[z], 1)
        res[f"{prefix}acc_{zn}"] = round(a, 2)
        accs.append(a)
    res[f"{prefix}acc_mean"] = round(sum(accs) / 4.0, 2)
    res[f"{prefix}acc_cross_chunk_mean"] = round((accs[0] + accs[1] + accs[2]) / 3.0, 2)
    res[f"{prefix}seam_drop_pts"] = round(res[f"{prefix}acc_near_chunk3"] - res[f"{prefix}acc_seam_chunk2"], 2)
    res[f"{prefix}in_bag_rate"] = round(100.0 * in_bag_hits / max(in_bag_tot, 1), 2)
    if not single_query_only:
        res["fast_state_mb_per_seq"] = round(state_mb, 3)
    return res


def train_arm(name: str, cfg, seed: int, steps: int, batch_size: int, seq_len: int, lr: float, eval_batches: int, sq_eval_batches: int) -> Dict[str, Any]:
    mesh, rep, sharded_2d = make_data_sharding()
    sharded_3d = NamedSharding(mesh, P(None, "data", None))

    train_gen = MultiChunkRulerGenerator(vocab_size=256, seq_len=seq_len, seed=seed)
    val_d = MultiChunkRulerGenerator(vocab_size=256, seq_len=seq_len, seed=seed + 500)
    val_sq = MultiChunkRulerGenerator(vocab_size=256, seq_len=seq_len, seed=seed + 1500)

    model = Continuum4JaxModel(cfg, rngs=nnx.Rngs(seed))
    p_info = count_parameters_jax(model)
    state_mb = (
        model.fast_pool.init_state(1, model.compute_dtype).bytes_per_sequence() / (1024.0 * 1024.0)
        if (model.fast_pool is not None and cfg.ulacet_enabled_for_phase())
        else 0.0
    )

    graphdef, params, buffers = nnx.split(model, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=steps, base_lr=lr, weight_decay=0.02)
    opt_state = tx.init(params)
    params, buffers, opt_state = jax.device_put(params, rep), jax.device_put(buffers, rep), jax.device_put(opt_state, rep)

    train_step = make_lm_train_step(graphdef, tx, grad_accum=1)

    @jax.jit
    def eval_fn(p, bufs, x, ans_pos, rk):
        m = nnx.merge(graphdef, p, bufs)
        out = m(x, None, training=False, need_logits=True, rng_key=rk)
        bi = jnp.arange(x.shape[0])[:, None]
        return jnp.argmax(out["logits"][bi, ans_pos], axis=-1)

    rng = jax.random.PRNGKey(seed)
    log_every = max(steps // 4, 1)
    compile_sec = 0.0
    train_elapsed = 0.0
    steady_tok = 0
    t_seg = time.perf_counter()

    for step in range(steps):
        rng, sk = jax.random.split(rng)
        x, y, _, _ = train_gen.next_batch(batch_size, single_query_only=False)
        xm = jax.device_put(x[None], sharded_3d)
        ym = jax.device_put(y[None], sharded_3d)
        if step == 0:
            tc = time.perf_counter()
            params, buffers, opt_state, (ce, _, _) = train_step(params, buffers, opt_state, xm, ym, sk)
            jax.block_until_ready(ce)
            compile_sec = time.perf_counter() - tc
            t_seg = time.perf_counter()
        else:
            params, buffers, opt_state, (ce, _, _) = train_step(params, buffers, opt_state, xm, ym, sk)
            steady_tok += int(x.size)

        if (step + 1) % log_every == 0 or step == steps - 1:
            jax.block_until_ready(ce)
            if step > 0:
                train_elapsed += time.perf_counter() - t_seg
            ev = _eval_seam(eval_fn, params, buffers, val_d, batch_size, min(3, eval_batches), sharded_2d, False, state_mb)
            sq = _eval_seam(eval_fn, params, buffers, val_sq, batch_size, min(4, sq_eval_batches), sharded_2d, True, state_mb)
            print(
                f"[{name}] step {step+1}/{steps} ({train_elapsed:.0f}s) | ce={float(ce):.3f} "
                f"| dense_x={ev['acc_cross_chunk_mean']:.1f}% | sq_x={sq['sq_acc_cross_chunk_mean']:.1f}% "
                f"(near={sq['sq_acc_near_chunk3']:.0f}%, in_bag={sq['sq_in_bag_rate']:.0f}%) | state={state_mb:.2f}MB"
            )
            t_seg = time.perf_counter()

    f_d = _eval_seam(eval_fn, params, buffers, val_d, batch_size, eval_batches, sharded_2d, False, state_mb)
    f_sq = _eval_seam(eval_fn, params, buffers, val_sq, batch_size, sq_eval_batches, sharded_2d, True, state_mb)
    return {
        "seed": seed,
        "params": p_info,
        "compile_sec": round(compile_sec, 2),
        "elapsed_sec": round(train_elapsed, 2),
        "tok_per_sec": round(steady_tok / max(train_elapsed, 1e-6), 1),
        "peak_hbm_mb": get_peak_hbm_mb(),
        "eval_dense_8q": f_d,
        "eval_single_query": f_sq,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX Exp 3 (Kill-Test C): Confound-Free Single-Query uLaCET RULER")
    parser.add_argument("--preset", choices=["tiny", "reasoning"], default="reasoning")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--sq-eval-batches", type=int, default=8)
    parser.add_argument("--enable-aux-losses", action="store_true")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp3_ruler_summary.json")
    args = parser.parse_args()

    hw = get_tpu_hardware_info()
    if hw["backend"] == "cpu" and args.preset == "tiny":
        args.dtype = "float32"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    chunk_len = args.seq_len // 4

    ref = MultiChunkRulerGenerator(vocab_size=256, seq_len=args.seq_len, seed=0)
    bag_ceil = round(ref.bag_of_values_ceiling_pct(), 3)
    h_n = sum(1.0 / k for k in range(1, ref.n_needles + 1))

    fn = c4_jax_tiny if args.preset == "tiny" else c4_jax_reasoning

    def mk(**kw):
        d = dict(
            vocab_size=256, max_seq_len=args.seq_len, compute_dtype=args.dtype,
            chunking_mode="none", chunk_core_always=True, fast_chunk_concepts=chunk_len,
            codec_swa_window=64, max_loops=1,
            use_sigreg=args.enable_aux_losses, use_world_model=args.enable_aux_losses,
        )
        d.update(kw)
        return fn(**d)

    arms = [
        ("FullAttn-UpperBound", mk(phase=2, chunk_core_always=False, use_ulacet_memory=False)),
        ("C4-NoFastMem", mk(phase=2, chunk_core_always=True, use_ulacet_memory=False)),
        ("C4-uLaCET-FullTarget", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False, fast_deep_write=False)),
        ("C4-uLaCET-FullTarget-DeepWrite", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False, fast_deep_write=True)),
        ("C4-uLaCET-GAP", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=True, fast_deep_write=False)),
    ]

    skip = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, cfg in arms:
        if name in skip:
            continue
        runs = []
        for s in seeds:
            print(f"\n--- Arm: {name} | seed={s} | aux={args.enable_aux_losses} | chunk={chunk_len} (bag_ceil={bag_ceil:.2f}%) ---")
            runs.append(train_arm(f"{name}[s{s}]", cfg, s, args.steps, args.batch_size, args.seq_len, args.lr, args.eval_batches, args.sq_eval_batches))
            jax.clear_caches()
        dk = list(runs[0]["eval_dense_8q"].keys())
        sk = list(runs[0]["eval_single_query"].keys())
        results[name] = {
            "params": runs[0]["params"],
            "n_seeds": len(runs),
            "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in runs) / len(runs), 2),
            "avg_tok_per_sec": round(sum(r["tok_per_sec"] for r in runs) / len(runs), 1),
            "max_peak_hbm_mb": round(max(r["peak_hbm_mb"] for r in runs), 1),
            "eval_single_query_summary": {k: compute_mean_std([float(r["eval_single_query"][k]) for r in runs]) for k in sk},
            "eval_dense_8q_summary": {k: compute_mean_std([float(r["eval_dense_8q"][k]) for r in runs]) for k in dk},
            "per_seed": [{"seed": r["seed"], "eval_single_query": r["eval_single_query"], "eval_dense_8q": r["eval_dense_8q"]} for r in runs],
        }

    cands = [k for k in ("C4-uLaCET-FullTarget", "C4-uLaCET-FullTarget-DeepWrite", "C4-uLaCET-GAP") if k in results]
    if "C4-NoFastMem" in results and cands:
        sqm = lambda k, f="sq_acc_cross_chunk_mean": results[k]["eval_single_query_summary"][f]["mean"]
        nf = sqm("C4-NoFastMem")
        best = max(cands, key=lambda k: sqm(k))
        bsq = sqm(best)
        fa = sqm("FullAttn-UpperBound") if "FullAttn-UpperBound" in results else None
        verdict = {
            "test": "JAX_Test_C_uLaCET_SingleQuery",
            "seeds": seeds,
            "ceilings": {
                "uniform_chance_pct": round(100.0 / ref.n_values, 3),
                "bag_of_values_ceiling_pct": bag_ceil,
                "dense_8q_elimination_ceiling_pct": round(100.0 * h_n / ref.n_needles, 2),
            },
            "full_attn_sq_cross_chunk_pct": fa,
            "nofast_sq_cross_chunk_pct": nf,
            "best_ulacet_arm": best,
            "best_ulacet_sq_cross_chunk_pct": bsq,
            "best_ulacet_sq_in_bag_rate_pct": sqm(best, "sq_in_bag_rate"),
            "best_vs_nofast_sq_pts": round(bsq - nf, 2),
            "passed_above_22pct": bsq > 22.0,
            "passed_strict_40pct": bsq >= 40.0,
            "passed": (bsq > 22.0) and ((bsq - nf) >= 5.0),
        }
    else:
        verdict = {"test": "JAX_Test_C_uLaCET_SingleQuery", "status": "partial_run"}

    save_result_summary({
        "experiment": "JAX_Exp3_KillTestC_uLaCET_LongContext",
        "hardware": hw,
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }, args.out)


if __name__ == "__main__":
    main()
