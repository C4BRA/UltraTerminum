"""Experiment 6 (JAX/TPU — Decisive Test 1): FineWeb-Edu Pruned Backbone & World-R^2 Showdown.

Runs ALL 5 arms on the SAME TPU runtime using native `jax.lax.ragged_dot`, rematerialized
chunked CE, strictly non-overlapping single-pass windows, and optional `.npy` Drive caching:
    1. Baseline-Transformer-MoE
    2. Baseline-KDA-MoE
    3. C4v4-Pruned-CE
    4. C4v4-Pruned-SIGReg-w0.03
    5. C4v4-Pruned-LaneSplit-w0.05

Supports `--preset micro` (exact PyTorch continuity) AND `--preset v6e_micro` (all dims
multiples of 256 to saturate Trillium's two 256x256 MXUs!).

Usage on Colab TPU v6e-1:
    python experiments_jax/exp6_fineweb_showdown.py --preset micro --dataset fineweb_edu --steps 1500 --batch-size 64 --cache-dir /content/drive/MyDrive/UltraTerminum_Cache
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
from flax import nnx

from continuum4_jax import (
    BaselineMoEJaxModel,
    Continuum4JaxModel,
    baseline_jax_micro,
    baseline_jax_v6e_micro,
    c4_jax_micro_v4,
    c4_jax_tiny,
    c4_jax_v6e_micro,
    count_parameters_jax,
    evaluate_test_a_verdict,
)
from continuum4_jax.data_np import make_text_batchers_np
from tpu_common import (
    get_tpu_hardware_info,
    reset_batcher_rng,
    save_result_summary,
    train_language_model_jax,
)


def _compact_history(hist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keep = (
        "step", "tokens_seen", "elapsed_sec", "train_ce", "val_ce", "val_ppl",
        "tok_per_sec", "moe_load_cv", "effective_rank_ratio", "concepts_eff_rank_ratio",
        "world_r2_h1", "world_r2_mean", "slow_prior_r2", "off_diag_cov_rms", "mean_var",
    )
    return [{k: r[k] for k in keep if k in r} for r in hist]


def _interp_ppl_at_time(hist: List[Dict[str, Any]], target_sec: float) -> Optional[float]:
    pts = [(float(r["elapsed_sec"]), float(r["val_ppl"])) for r in hist if "elapsed_sec" in r and "val_ppl" in r]
    if not pts or target_sec < pts[0][0] or target_sec > pts[-1][0]:
        return None
    for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
        if t0 <= target_sec <= t1:
            if t1 <= t0:
                return round(p1, 3)
            return round(p0 + ((target_sec - t0) / (t1 - t0)) * (p1 - p0), 3)
    return round(pts[-1][1], 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX Exp 6: FineWeb-Edu Pruned Backbone & World-R^2 Showdown")
    parser.add_argument("--preset", choices=["tiny", "micro", "v6e_micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--eval-every", type=int, default=375)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=55_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--cache-dir", type=str, default="", help="Optional folder (e.g. Google Drive) to cache .npy token shards")
    parser.add_argument("--sigreg-weight", type=float, default=0.03)
    parser.add_argument("--lane-split-weight", type=float, default=0.05)
    parser.add_argument("--world-weight", type=float, default=0.15)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp6_fineweb_showdown.json")
    args = parser.parse_args()

    hw = get_tpu_hardware_info()
    if hw["backend"] == "cpu" and args.preset == "tiny":
        args.dtype = "float32"

    vocab_size = 256 if args.dataset == "synthetic" else (50432 if args.preset == "v6e_micro" else 50257)
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm + args.seq_len + 1)

    print(
        f"Running JAX Exp 6 on {hw['profile']} ({hw['device_kind']}) | preset={args.preset} "
        f"| dataset={args.dataset} | tokens/arm={tokens_per_arm/1e6:.2f}M | buffer>={cached_req/1e6:.2f}M"
    )
    train_b, val_b = make_text_batchers_np(
        dataset=args.dataset, seq_len=args.seq_len, vocab_size=vocab_size,
        train_tokens=cached_req, val_tokens=args.val_tokens, seed=args.seed,
        cache_dir=(args.cache_dir.strip() or None),
    )
    actual_cached = len(train_b.data) if hasattr(train_b, "data") else tokens_per_arm
    n_win = getattr(train_b, "_n_win", None)
    data_hygiene = {
        "tokens_per_arm": tokens_per_arm,
        "cached_train_tokens": int(actual_cached),
        "disjoint_windows_available": n_win,
        "windows_needed": args.steps * args.batch_size * args.grad_accum,
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "strict_non_overlapping_single_pass": (
            (args.steps * args.batch_size * args.grad_accum) <= n_win if n_win is not None else True
        ),
    }

    if args.preset == "tiny":
        tf_cfg = baseline_jax_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        kda_cfg = baseline_jax_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128, ce_chunk_tokens=128)
        mk = lambda **kw: c4_jax_tiny(vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, phase=1, use_ulacet_memory=False, **kw)
    elif args.preset == "v6e_micro":
        tf_cfg = baseline_jax_v6e_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_cfg = baseline_jax_v6e_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        mk = lambda **kw: c4_jax_v6e_micro(vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, phase=1, use_ulacet_memory=False, **kw)
    else:
        tf_cfg = baseline_jax_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        kda_cfg = baseline_jax_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype)
        mk = lambda **kw: c4_jax_micro_v4(vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype, phase=1, use_ulacet_memory=False, **kw)

    sig_name = f"C4v4-Pruned-SIGReg-w{args.sigreg_weight:g}"
    lane_name = f"C4v4-Pruned-LaneSplit-w{args.lane_split_weight:g}"
    arm_specs: List[Tuple[str, Any]] = [
        ("Baseline-Transformer-MoE", lambda r: BaselineMoEJaxModel(tf_cfg, rngs=r)),
        ("Baseline-KDA-MoE", lambda r: BaselineMoEJaxModel(kda_cfg, rngs=r)),
        ("C4v4-Pruned-CE", lambda r: Continuum4JaxModel(mk(use_sigreg=False, use_world_model=False), rngs=r)),
        (sig_name, lambda r: Continuum4JaxModel(mk(use_sigreg=True, use_world_model=True, sigreg_loss_weight=args.sigreg_weight, world_loss_weight=args.world_weight), rngs=r)),
        (lane_name, lambda r: Continuum4JaxModel(mk(use_sigreg=True, use_world_model=True, sigreg_on_world_lane=True, sigreg_loss_weight=args.lane_split_weight, world_loss_weight=args.world_weight), rngs=r)),
    ]

    skip = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, factory in arm_specs:
        if name in skip:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)
        model = factory(nnx.Rngs(args.seed))
        params = count_parameters_jax(model)
        print(f"\n--- Arm: {name} | total={params['total_params']/1e6:.2f}M | active={params['active_neural_params']/1e6:.2f}M ---")
        res = train_language_model_jax(
            model=model, train_batcher=train_b, val_batcher=val_b,
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr=args.lr, eval_every=args.eval_every, eval_batches=args.eval_batches,
            seed=args.seed, label=name,
        )
        res["params"] = params
        results[name] = res
        del model
        jax.clear_caches()

    verdict: Dict[str, Any] = {"test": "JAX_Exp6_FineWeb_Backbone_and_WorldR2"}
    if "C4v4-Pruned-CE" in results:
        ce_ppl = results["C4v4-Pruned-CE"]["final"]["val_ppl"]
        ce_tps = results["C4v4-Pruned-CE"]["avg_tok_per_sec"]
        ce_sec = results["C4v4-Pruned-CE"]["elapsed_sec"]
        verdict["c4v4_ce_val_ppl"] = ce_ppl
        for bname, short in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bname in results:
                bppl = results[bname]["final"]["val_ppl"]
                btps = results[bname]["avg_tok_per_sec"]
                verdict[f"c4v4_ce_vs_{short}_ppl_pct"] = round(100.0 * (ce_ppl - bppl) / max(bppl, 1e-6), 2)
                verdict[f"c4v4_ce_vs_{short}_speed_ratio"] = round(ce_tps / max(btps, 1e-6), 3)
                min_t = min(ce_sec, results[bname]["elapsed_sec"])
                verdict[f"iso_wallclock_{short}_sec"] = round(min_t, 1)
                verdict[f"iso_wallclock_c4v4_ppl_at_{short}"] = _interp_ppl_at_time(results["C4v4-Pruned-CE"]["history"], min_t)
                verdict[f"iso_wallclock_{short}_ppl"] = _interp_ppl_at_time(results[bname]["history"], min_t)
        base_ref = results["Baseline-Transformer-MoE"]["final"]["val_ppl"] if "Baseline-Transformer-MoE" in results else ce_ppl
        for aname in (sig_name, lane_name):
            if aname in results:
                af = results[aname]["final"]
                tv = evaluate_test_a_verdict(base_ref, ce_ppl, af["val_ppl"], af.get("effective_rank_ratio", 0.0))
                tv["world_r2_h1"] = af.get("world_r2_h1")
                tv["world_r2_mean"] = af.get("world_r2_mean")
                tv["slow_prior_r2"] = af.get("slow_prior_r2")
                if "concepts_eff_rank_ratio" in af:
                    tv["concepts_eff_rank_ratio"] = af["concepts_eff_rank_ratio"]
                tv["world_head_meaningful_r2_gt_0.10"] = (af.get("world_r2_h1") or 0.0) > 0.10
                verdict[aname] = tv

    summary = {
        "experiment": "JAX_Exp6_FineWeb_Backbone_Showdown",
        "hardware": hw,
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"],
                "compile_sec": v["compile_sec"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_hbm_mb": v["peak_hbm_mb"],
                "final": v["final"],
                "history": _compact_history(v["history"]),
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
