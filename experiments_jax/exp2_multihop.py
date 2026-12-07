"""Experiment 2 (JAX/TPU — Kill-Tests B & D): Fast XLA-Fused Multi-Hop Pointer Chasing.

Because `sinkhorn_knopp` + `mHC` fuse into a single XLA VPU kernel on TPU, this eliminates
the 40% eager CPU launch overhead seen on GPU in Round 3. Aux losses (`SIGReg`/`WM`) are
OFF by default (`--enable-aux-losses` opt-in) so sparse 12/128 queries aren't drowned out.

Usage on Colab TPU v6e-1 (~1-3 min per seed!):
    python experiments_jax/exp2_multihop.py --preset reasoning --steps 1800 --batch-size 512 --seeds 42,43,44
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
from continuum4_jax.data_np import MultiHopReasoningGenerator
from tpu_common import (
    compute_mean_std,
    get_peak_hbm_mb,
    get_tpu_hardware_info,
    make_data_sharding,
    make_lm_train_step,
    make_tx,
    save_result_summary,
)


def _eval_by_hop(eval_fn, params, buffers, gen: MultiHopReasoningGenerator, batch_size: int, n_batches: int, sharded_2d) -> Dict[str, float]:
    correct = {h: 0 for h in range(gen.min_hops, gen.max_hops + 1)}
    total = {h: 0 for h in range(gen.min_hops, gen.max_hops + 1)}
    gains: List[float] = []
    for i in range(n_batches):
        x, y, ans_pos, q_hops = gen.next_batch(batch_size)
        preds, gain = eval_fn(
            params, buffers,
            jax.device_put(x, sharded_2d), jax.device_put(y, sharded_2d),
            jax.device_put(ans_pos, sharded_2d), jax.random.PRNGKey(7000 + i),
        )
        p_np = np.asarray(preds)
        b_idx = np.arange(x.shape[0])[:, None]
        gold = y[b_idx, ans_pos]
        valid = gold != -100
        hits = (p_np == gold) & valid
        for h in correct:
            hm = (q_hops == h) & valid
            correct[h] += int((hits & hm).sum())
            total[h] += int(hm.sum())
        gains.append(float(gain))

    scores: Dict[str, float] = {}
    accs = []
    for h in sorted(correct):
        a = 100.0 * correct[h] / max(total[h], 1)
        scores[f"acc_{h}hop"] = round(a, 2)
        accs.append(a)
    scores["acc_mean"] = round(sum(accs) / max(len(accs), 1), 2)
    scores["acc_hard_3_4hop"] = round(0.5 * (scores.get("acc_3hop", 0.0) + scores.get("acc_4hop", 0.0)), 2)
    scores["loop_monotonic_gain"] = round(sum(gains) / max(len(gains), 1), 5)
    return scores


def train_arm(name: str, cfg, seed: int, steps: int, batch_size: int, seq_len: int, lr: float, eval_batches: int) -> Dict[str, Any]:
    mesh, rep, sharded_2d = make_data_sharding()
    sharded_3d = NamedSharding(mesh, P(None, "data", None))

    train_gen = MultiHopReasoningGenerator(vocab_size=256, seq_len=seq_len, n_nodes=16, n_queries=12, seed=seed)
    val_gen = MultiHopReasoningGenerator(vocab_size=256, seq_len=seq_len, n_nodes=16, n_queries=12, seed=seed + 500)

    model = Continuum4JaxModel(cfg, rngs=nnx.Rngs(seed))
    p_info = count_parameters_jax(model)
    graphdef, params, buffers = nnx.split(model, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=steps, base_lr=lr, weight_decay=0.02)
    opt_state = tx.init(params)
    params, buffers, opt_state = jax.device_put(params, rep), jax.device_put(buffers, rep), jax.device_put(opt_state, rep)

    train_step = make_lm_train_step(graphdef, tx, grad_accum=1)

    @jax.jit
    def eval_fn(p, bufs, x, y, ans_pos, rk):
        m = nnx.merge(graphdef, p, bufs)
        out = m(x, y, training=False, need_logits=True, rng_key=rk)
        bi = jnp.arange(x.shape[0])[:, None]
        preds = jnp.argmax(out["logits"][bi, ans_pos], axis=-1)
        return preds, out.get("loop_monotonic_gain", jnp.zeros((), dtype=jnp.float32))

    rng = jax.random.PRNGKey(seed)
    log_every = max(steps // 4, 1)
    compile_sec = 0.0
    train_elapsed = 0.0
    steady_tok = 0
    t_seg = time.perf_counter()

    for step in range(steps):
        rng, sk = jax.random.split(rng)
        x, y, _, _ = train_gen.next_batch(batch_size)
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
            ev = _eval_by_hop(eval_fn, params, buffers, val_gen, batch_size, min(3, eval_batches), sharded_2d)
            print(
                f"[{name}] step {step+1}/{steps} ({train_elapsed:.0f}s) | ce={float(ce):.3f} "
                f"| mean={ev['acc_mean']:.1f}% (1h={ev['acc_1hop']:.0f}%, 2h={ev['acc_2hop']:.0f}%, "
                f"3h={ev['acc_3hop']:.0f}%, 4h={ev['acc_4hop']:.0f}%)"
            )
            t_seg = time.perf_counter()

    final_ev = _eval_by_hop(eval_fn, params, buffers, val_gen, batch_size, eval_batches, sharded_2d)
    return {
        "seed": seed,
        "params": p_info,
        "compile_sec": round(compile_sec, 2),
        "elapsed_sec": round(train_elapsed, 2),
        "tok_per_sec": round(steady_tok / max(train_elapsed, 1e-6), 1),
        "peak_hbm_mb": get_peak_hbm_mb(),
        "eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX Exp 2 (Kill-Tests B & D): mHC + Depth Buckets")
    parser.add_argument("--preset", choices=["tiny", "reasoning"], default="reasoning")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--enable-aux-losses", action="store_true")
    parser.add_argument("--trm-detach", action="store_true")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp2_multihop_summary.json")
    args = parser.parse_args()

    hw = get_tpu_hardware_info()
    if hw["backend"] == "cpu" and args.preset == "tiny":
        args.dtype = "float32"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    fn = c4_jax_tiny if args.preset == "tiny" else c4_jax_reasoning
    mk = lambda **kw: fn(
        vocab_size=256, max_seq_len=args.seq_len, compute_dtype=args.dtype, phase=2,
        chunking_mode="none", use_ulacet_memory=False,
        use_sigreg=args.enable_aux_losses, use_world_model=args.enable_aux_losses,
        trm_detached_loops=args.trm_detach, loop_target_fracs=(1.0, 0.70, 0.50, 0.35), **kw,
    )

    arms = [
        ("Loop1-Control", mk(max_loops=1, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Uniform-4Loops", mk(max_loops=4, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Random-Depth-Control", mk(max_loops=4, depth_routing_mode="random", use_mhc=True)),
        ("C4-Learned-MoR", mk(max_loops=4, depth_routing_mode="learned_mor", use_mhc=True)),
        ("C4-GapBucketed-mHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=True)),
        ("C4-GapBucketed-NoMHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=False)),
    ]

    skip = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, cfg in arms:
        if name in skip:
            continue
        runs = []
        for s in seeds:
            print(f"\n--- Arm: {name} | seed={s} | aux={args.enable_aux_losses} (chance=6.25%) ---")
            runs.append(train_arm(f"{name}[s{s}]", cfg, s, args.steps, args.batch_size, args.seq_len, args.lr, args.eval_batches))
            jax.clear_caches()
        ek = list(runs[0]["eval"].keys())
        results[name] = {
            "params": runs[0]["params"],
            "n_seeds": len(runs),
            "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in runs) / len(runs), 2),
            "avg_tok_per_sec": round(sum(r["tok_per_sec"] for r in runs) / len(runs), 1),
            "max_peak_hbm_mb": round(max(r["peak_hbm_mb"] for r in runs), 1),
            "eval_summary": {k: compute_mean_std([float(r["eval"][k]) for r in runs]) for k in ek},
            "per_seed": [{"seed": r["seed"], "eval": r["eval"], "elapsed_sec": r["elapsed_sec"]} for r in runs],
        }

    req = ("Loop1-Control", "C4-Uniform-4Loops", "C4-Random-Depth-Control", "C4-Learned-MoR", "C4-GapBucketed-mHC", "C4-GapBucketed-NoMHC")
    if all(k in results for k in req):
        gm = lambda k, f="acc_mean": results[k]["eval_summary"][f]["mean"]
        gap, uni, l1, rnd, mor, nom = gm("C4-GapBucketed-mHC"), gm("C4-Uniform-4Loops"), gm("Loop1-Control"), gm("C4-Random-Depth-Control"), gm("C4-Learned-MoR"), gm("C4-GapBucketed-NoMHC")
        verdict = {
            "test": "JAX_Test_B_D_mHC_GapBucketed_Depth",
            "seeds": seeds,
            "chance_acc_pct": 6.25,
            "uniform4_grokked_gt_25pct": uni >= 25.0,
            "uniform4_vs_loop1_gain_pts": round(uni - l1, 2),
            "gap_vs_loop1_gain_pts": round(gap - l1, 2),
            "gap_vs_random_depth_pts": round(gap - rnd, 2),
            "gap_vs_learned_mor_pts": round(gap - mor, 2),
            "mhc_vs_nomhc_pts": round(gap - nom, 2),
            "passed_all": (uni >= 25.0) and ((gap - l1) >= 3.0) and ((gap - rnd) > 0.0) and ((gap - mor) >= -2.0),
        }
    else:
        verdict = {"test": "JAX_Test_B_D_mHC_GapBucketed_Depth", "status": "partial_run"}

    save_result_summary({
        "experiment": "JAX_Exp2_KillTestB_D_mHC_Recurrence",
        "hardware": hw,
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }, args.out)


if __name__ == "__main__":
    main()
