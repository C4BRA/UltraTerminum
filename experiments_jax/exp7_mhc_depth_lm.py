"""Experiment 7 (JAX/TPU — Decisive Test 2): KDA, 4-Lane mHC & Looped Depth Attribution.

Isolates exact perplexity & throughput contributions of every remaining component inside `C4v4`:
    1. C4v4-AllAttn-NoMHC-K1     (Tier-0 all SWA + 1-lane residual + K=1)
    2. C4v4-KDA-NoMHC-K1         (+ KDA linear attention)
    3. C4v4-KDA-mHC-K1           (+ 4-lane Birkhoff mHC)
    4. C4v4-KDA-mHC-K2-Uniform   (+ 2-loop shared-KV recurrence, full BPTT)
    5. C4v4-KDA-mHC-K4-Gap       (+ 4-loop predictive-gap depth buckets, TRM selective detach)

Usage on Colab TPU v6e-1:
    python experiments_jax/exp7_mhc_depth_lm.py --preset micro --dataset fineweb_edu --steps 1200 --batch-size 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax
from flax import nnx

from continuum4_jax import (
    Continuum4JaxModel,
    c4_jax_micro_v4,
    c4_jax_tiny,
    c4_jax_v6e_micro,
    count_parameters_jax,
)
from continuum4_jax.data_np import make_text_batchers_np
from tpu_common import (
    get_tpu_hardware_info,
    reset_batcher_rng,
    save_result_summary,
    train_language_model_jax,
)


def _pct(new: float, ref: float) -> float:
    return round(100.0 * (new - ref) / max(ref, 1e-6), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX Exp 7: KDA, mHC & Looped Depth Real-Text Attribution")
    parser.add_argument("--preset", choices=["tiny", "micro", "v6e_micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=45_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--with-sigreg", action="store_true")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/jax_exp7_mhc_depth_lm.json")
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
    actual_cached = len(train_b.data) if hasattr(train_b, "data") else tokens_per_arm
    n_win = getattr(train_b, "_n_win", None)
    data_hygiene = {
        "tokens_per_arm": tokens_per_arm,
        "cached_train_tokens": int(actual_cached),
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "strict_non_overlapping_single_pass": (
            (args.steps * args.batch_size * args.grad_accum) <= n_win if n_win is not None else True
        ),
    }

    fn = {"tiny": c4_jax_tiny, "micro": c4_jax_micro_v4, "v6e_micro": c4_jax_v6e_micro}[args.preset]

    def mk(**kw):
        return fn(
            vocab_size=vocab_size, max_seq_len=args.seq_len, compute_dtype=args.dtype,
            use_ulacet_memory=False, use_sigreg=args.with_sigreg, use_world_model=args.with_sigreg,
            sigreg_loss_weight=0.03, world_loss_weight=0.15, **kw,
        )

    arm_specs: List[Tuple[str, Any]] = [
        ("C4v4-AllAttn-NoMHC-K1", lambda r: Continuum4JaxModel(mk(phase=1, codec_all_attn=True, use_mhc=False, max_loops=1), rngs=r)),
        ("C4v4-KDA-NoMHC-K1", lambda r: Continuum4JaxModel(mk(phase=1, codec_all_attn=False, use_mhc=False, max_loops=1), rngs=r)),
        ("C4v4-KDA-mHC-K1", lambda r: Continuum4JaxModel(mk(phase=1, codec_all_attn=False, use_mhc=True, max_loops=1), rngs=r)),
        ("C4v4-KDA-mHC-K2-Uniform", lambda r: Continuum4JaxModel(mk(phase=2, codec_all_attn=False, use_mhc=True, max_loops=2, depth_routing_mode="uniform", trm_detached_loops=False), rngs=r)),
        ("C4v4-KDA-mHC-K4-Gap", lambda r: Continuum4JaxModel(mk(phase=2, codec_all_attn=False, use_mhc=True, max_loops=4, depth_routing_mode="predictive_gap", trm_detached_loops=True), rngs=r)),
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

    def _pair(a: str, b: str, prefix: str, out: Dict[str, Any]):
        if a in results and b in results:
            out[f"{prefix}_ppl_pct"] = _pct(results[a]["final"]["val_ppl"], results[b]["final"]["val_ppl"])
            out[f"{prefix}_speed_ratio"] = round(results[a]["avg_tok_per_sec"] / max(results[b]["avg_tok_per_sec"], 1e-6), 3)

    verdict: Dict[str, Any] = {"test": "JAX_Exp7_KDA_mHC_Loop_Attribution"}
    _pair("C4v4-KDA-NoMHC-K1", "C4v4-AllAttn-NoMHC-K1", "kda_vs_swa", verdict)
    _pair("C4v4-KDA-mHC-K1", "C4v4-KDA-NoMHC-K1", "mhc_vs_nomhc", verdict)
    _pair("C4v4-KDA-mHC-K2-Uniform", "C4v4-KDA-mHC-K1", "loop2_vs_loop1", verdict)
    _pair("C4v4-KDA-mHC-K4-Gap", "C4v4-KDA-mHC-K1", "loop4gap_vs_loop1", verdict)

    keep_h = ("step", "tokens_seen", "elapsed_sec", "train_ce", "val_ce", "val_ppl", "tok_per_sec", "moe_load_cv", "effective_rank_ratio")
    summary = {
        "experiment": "JAX_Exp7_KDA_mHC_Loop_Attribution",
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
                "history": [{hk: r[hk] for hk in keep_h if hk in r} for r in v["history"]],
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
