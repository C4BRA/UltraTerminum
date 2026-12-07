"""Experiment 7 (v4 Decisive Test 2): KDA, 4-Lane mHC & Looped Depth Attribution on Real Text.

Clean, CE-only, strictly non-overlapping single-pass attribution answering WHY `C4v4`
(`NoChunk-NoEngram`) matched `Baseline-Transformer-MoE` with 35.7% fewer total params,
and whether 4-lane `mHC` and looped recurrence (`K=2`, `K=4`) actually improve language
modeling perplexity per token AND per wall-clock second on `FineWeb-Edu`:

Arms (5):
    1. C4v4-AllAttn-NoMHC-K1     : Tier-0 all SWA + 1-lane residual + K=1 (control)
    2. C4v4-KDA-NoMHC-K1         : Tier-0 KDA/SWA + 1-lane residual + K=1 (isolates KDA!)
    3. C4v4-KDA-mHC-K1           : Tier-0 KDA/SWA + 4-lane Birkhoff mHC + K=1 (isolates mHC!)
    4. C4v4-KDA-mHC-K2-Uniform   : + 2-loop shared-KV recurrence (full BPTT, isolates K=2!)
    5. C4v4-KDA-mHC-K4-Gap       : + 4-loop predictive-gap depth buckets (TRM selective detach)

Usage on Colab L4 (~35-50 min, ~1.0-1.3 CU at 1000 steps):
    python experiments/exp7_v4_mhc_ablation_lm.py --dataset fineweb_edu --steps 1000 --batch-size 32 --grad-accum 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import (
    get_best_device,
    reset_batcher_rng,
    save_result_summary,
    train_language_model,
)
from continuum4.config import c4_micro_v4, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters
from continuum4.model import Continuum4Model


def _pct(new: float, ref: float) -> float:
    return round(100.0 * (new - ref) / max(ref, 1e-6), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7: KDA, mHC & Looped Depth Real-Text Attribution")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=25_000_000)
    parser.add_argument("--with-sigreg", action="store_true", help="Include calibrated SIGReg w=0.03 + WM on all arms")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=str, default="runs/exp7_v4_mhc_depth_lm.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm + args.seq_len + 1)

    print(
        f"Running Experiment 7 (KDA / mHC / Loop Attribution) on device={device} | preset={args.preset} "
        f"| dataset={args.dataset} | tokens/arm={tokens_per_arm/1e6:.2f}M | with_sigreg={args.with_sigreg}"
    )
    train_b, val_b = make_text_batchers(
        dataset=args.dataset, seq_len=args.seq_len, vocab_size=vocab_size,
        train_tokens=cached_req, seed=args.seed,
    )
    actual_cached = len(train_b.data) if hasattr(train_b, "data") else tokens_per_arm
    n_disjoint_win = getattr(train_b, "_n_win", None)
    data_hygiene = {
        "tokens_per_arm": tokens_per_arm,
        "cached_train_tokens": int(actual_cached),
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "strict_non_overlapping_single_pass": (
            (args.steps * args.batch_size * args.grad_accum) <= n_disjoint_win
            if n_disjoint_win is not None else True
        ),
    }

    def mk(**kw):
        common_kw = dict(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            use_engram=False,
            use_dynamic_chunking=False,
            chunking_mode="none",
            use_ulacet_memory=False,
            use_sigreg=args.with_sigreg,
            use_world_model=args.with_sigreg,
            sigreg_loss_weight=0.03,
            world_loss_weight=0.15,
        )
        common_kw.update(kw)
        return c4_tiny(**common_kw) if args.preset == "tiny" else c4_micro_v4(**common_kw)

    arm_specs: List[Tuple[str, Any]] = [
        ("C4v4-AllAttn-NoMHC-K1", lambda: Continuum4Model(mk(phase=1, codec_all_attn=True, use_mhc=False, max_loops=1))),
        ("C4v4-KDA-NoMHC-K1", lambda: Continuum4Model(mk(phase=1, codec_all_attn=False, use_mhc=False, max_loops=1))),
        ("C4v4-KDA-mHC-K1", lambda: Continuum4Model(mk(phase=1, codec_all_attn=False, use_mhc=True, max_loops=1))),
        ("C4v4-KDA-mHC-K2-Uniform", lambda: Continuum4Model(mk(phase=2, codec_all_attn=False, use_mhc=True, max_loops=2, depth_routing_mode="uniform", trm_detached_loops=False))),
        ("C4v4-KDA-mHC-K4-Gap", lambda: Continuum4Model(mk(phase=2, codec_all_attn=False, use_mhc=True, max_loops=4, depth_routing_mode="predictive_gap", trm_detached_loops=True))),
    ]

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, factory in arm_specs:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        torch.manual_seed(args.seed)
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)

        model = factory()
        params = count_parameters(model)
        print(
            f"\n--- Arm: {name} | total={params['total_params']/1e6:.2f}M "
            f"| active={params['active_neural_params']/1e6:.2f}M ---"
        )
        res = train_language_model(
            model=model, train_batcher=train_b, val_batcher=val_b,
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr=args.lr, eval_every=args.eval_every, eval_batches=args.eval_batches,
            device=device, label=name, compile_model=args.compile,
        )
        res["params"] = params
        results[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _pair(a: str, b: str, key_prefix: str, out: Dict[str, Any]) -> None:
        if a in results and b in results:
            pa, pb = results[a]["final"]["val_ppl"], results[b]["final"]["val_ppl"]
            ta, tb = results[a]["avg_tok_per_sec"], results[b]["avg_tok_per_sec"]
            out[f"{key_prefix}_ppl_pct"] = _pct(pa, pb)
            out[f"{key_prefix}_speed_ratio"] = round(ta / max(tb, 1e-6), 3)

    verdict: Dict[str, Any] = {"test": "Exp7_v4_KDA_mHC_Loop_Attribution"}
    _pair("C4v4-KDA-NoMHC-K1", "C4v4-AllAttn-NoMHC-K1", "kda_vs_swa", verdict)
    _pair("C4v4-KDA-mHC-K1", "C4v4-KDA-NoMHC-K1", "mhc_vs_nomhc", verdict)
    _pair("C4v4-KDA-mHC-K2-Uniform", "C4v4-KDA-mHC-K1", "loop2_vs_loop1", verdict)
    _pair("C4v4-KDA-mHC-K4-Gap", "C4v4-KDA-mHC-K1", "loop4gap_vs_loop1", verdict)

    recs = []
    if "kda_vs_swa_ppl_pct" in verdict:
        recs.append(f"KDA vs SWA: {verdict['kda_vs_swa_ppl_pct']:+.2f}% PPL ({verdict['kda_vs_swa_speed_ratio']:.2f}x speed)")
    if "mhc_vs_nomhc_ppl_pct" in verdict:
        recs.append(f"4-lane mHC vs 1-lane: {verdict['mhc_vs_nomhc_ppl_pct']:+.2f}% PPL ({verdict['mhc_vs_nomhc_speed_ratio']:.2f}x speed)")
    if "loop2_vs_loop1_ppl_pct" in verdict:
        recs.append(f"Loop K=2 vs K=1: {verdict['loop2_vs_loop1_ppl_pct']:+.2f}% PPL ({verdict['loop2_vs_loop1_speed_ratio']:.2f}x speed)")
    if "loop4gap_vs_loop1_ppl_pct" in verdict:
        recs.append(f"Loop K=4 Gap vs K=1: {verdict['loop4gap_vs_loop1_ppl_pct']:+.2f}% PPL ({verdict['loop4gap_vs_loop1_speed_ratio']:.2f}x speed)")
    verdict["summary"] = " | ".join(recs) if recs else "partial_run"

    keep_h = ("step", "tokens_seen", "elapsed_sec", "train_ce", "val_ce", "val_ppl", "tok_per_sec", "moe_load_cv", "effective_rank_ratio")
    summary = {
        "experiment": "Exp7_v4_KDA_mHC_Loop_Attribution",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_vram_mb": v["peak_vram_mb"],
                "final": v["final"],
                "history": [{hk: r[hk] for hk in keep_h if hk in r} for r in v["history"]],
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
