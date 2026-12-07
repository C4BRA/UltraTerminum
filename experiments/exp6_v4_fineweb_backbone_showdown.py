"""Experiment 6 (v4 Decisive Test 1): FineWeb-Edu Pruned Backbone & SIGReg World-R^2 Showdown.

Graduates from TinyStories to diverse web text (FineWeb-Edu sample-10BT) with strictly
NON-OVERLAPPING single-pass token windows (0% repeat inside epoch 1) and paired RNG order,
comparing our Exp-5-pruned `C4v4` backbone (`NoChunk`, `NoEngram`, FlashAttention-2, `2/2`
`grouped_mm`) directly against fixed `10/10` `grouped_mm` baselines:

Arms (5):
    1. Baseline-Transformer-MoE  (91.59M total / 47.35M active)
    2. Baseline-KDA-MoE          (93.43M total / 49.19M active — 2-pillar industrial hybrid)
    3. C4v4-Pruned-CE            (58.92M total / 44.76M active — CE only)
    4. C4v4-Pruned-SIGReg-w0.03  (58.92M total / 44.76M active + SIGReg lambda=0.03 + WM)
    5. C4v4-Pruned-LaneSplit-w0.05 (58.92M total / 44.76M active + Lane-1 isolated SIGReg)

Answers three critical questions in ONE controlled run:
    Q1. Does `C4v4` match/beat `Baseline-Transformer-MoE` and `Baseline-KDA-MoE` on real web text
        at BOTH iso-tokens AND iso-wall-clock (now that baselines run `10/10` `grouped_mm`)?
    Q2. Does Kill-Test A (`eff_rank_ratio >= 0.40`, `PPL delta <= +3%`) hold on unchunked FineWeb-Edu?
    Q3. Does `world_head` learn genuine predictive dynamics (`world_r2_h1 > 0.10`), and does
        `LaneSplit` preserve encoder `concepts_eff_rank_ratio` or decouple into isotropic noise?

Usage on Colab L4 (~35-45 min, ~1.0-1.2 CU at 1200 steps):
    python experiments/exp6_v4_fineweb_backbone_showdown.py --dataset fineweb_edu --steps 1200 --batch-size 32 --grad-accum 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import (
    get_best_device,
    reset_batcher_rng,
    save_result_summary,
    train_language_model,
)
from continuum4.config import baseline_micro, c4_micro_v4, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters, evaluate_test_a_verdict
from continuum4.model import BaselineMoEModel, Continuum4Model
from continuum4.routing import AuxLossFreeMoE


def _compact_history(hist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keep = (
        "step", "tokens_seen", "elapsed_sec", "train_ce", "val_ce", "val_ppl",
        "tok_per_sec", "moe_load_cv", "effective_rank_ratio", "concepts_eff_rank_ratio",
        "world_r2_h1", "world_r2_mean", "slow_prior_r2", "off_diag_cov_rms", "mean_var",
    )
    return [{k: r[k] for k in keep if k in r} for r in hist]


def _interp_ppl_at_time(hist: List[Dict[str, Any]], target_sec: float) -> Optional[float]:
    """Linearly interpolate validation PPL at target wall-clock seconds."""
    pts = [(float(r["elapsed_sec"]), float(r["val_ppl"])) for r in hist if "elapsed_sec" in r and "val_ppl" in r]
    if not pts or target_sec < pts[0][0] or target_sec > pts[-1][0]:
        return None
    for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
        if t0 <= target_sec <= t1:
            if t1 <= t0:
                return round(p1, 3)
            frac = (target_sec - t0) / (t1 - t0)
            return round(p0 + frac * (p1 - p0), 3)
    return round(pts[-1][1], 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: FineWeb-Edu Pruned C4v4 Backbone & World-R^2 Showdown")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=25_000_000)
    parser.add_argument("--sigreg-weight", type=float, default=0.03)
    parser.add_argument("--lane-split-weight", type=float, default=0.05)
    parser.add_argument("--world-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=str, default="runs/exp6_v4_fineweb_showdown.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm + args.seq_len + 1)

    print(
        f"Running Experiment 6 (v4 FineWeb-Edu Showdown) on device={device} | preset={args.preset} "
        f"| dataset={args.dataset} | tokens/arm={tokens_per_arm/1e6:.2f}M | disjoint buffer>={cached_req/1e6:.2f}M"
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
        "disjoint_windows_available": n_disjoint_win,
        "windows_needed": args.steps * args.batch_size * args.grad_accum,
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "strict_non_overlapping_single_pass": (
            (args.steps * args.batch_size * args.grad_accum) <= n_disjoint_win
            if n_disjoint_win is not None else True
        ),
    }

    if args.preset == "tiny":
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        mk = lambda **kw: c4_tiny(
            vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1,
            use_engram=False, use_dynamic_chunking=False, chunking_mode="none",
            use_ulacet_memory=False, **kw,
        )
    else:
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        mk = lambda **kw: c4_micro_v4(
            vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1,
            use_ulacet_memory=False, **kw,
        )

    sig_name = f"C4v4-Pruned-SIGReg-w{args.sigreg_weight:g}"
    lane_name = f"C4v4-Pruned-LaneSplit-w{args.lane_split_weight:g}"
    arm_specs: List[Tuple[str, Any]] = [
        ("Baseline-Transformer-MoE", lambda: BaselineMoEModel(tf_cfg)),
        ("Baseline-KDA-MoE", lambda: BaselineMoEModel(kda_cfg)),
        ("C4v4-Pruned-CE", lambda: Continuum4Model(mk(use_sigreg=False, use_world_model=False))),
        (sig_name, lambda: Continuum4Model(mk(use_sigreg=True, use_world_model=True, sigreg_loss_weight=args.sigreg_weight, world_loss_weight=args.world_weight))),
        (lane_name, lambda: Continuum4Model(mk(use_sigreg=True, use_world_model=True, sigreg_on_world_lane=True, sigreg_loss_weight=args.lane_split_weight, world_loss_weight=args.world_weight))),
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
        moes = [m for m in model.modules() if isinstance(m, AuxLossFreeMoE)]
        g_ok = sum(1 for m in moes if m._grouped_mm_ok is True)
        res["params"] = params
        res["grouped_mm_layers"] = f"{g_ok}/{len(moes)}"
        results[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verdict: Dict[str, Any] = {"test": "Exp6_v4_FineWeb_Backbone_and_WorldR2"}
    if "C4v4-Pruned-CE" in results:
        ce_ppl = results["C4v4-Pruned-CE"]["final"]["val_ppl"]
        ce_tps = results["C4v4-Pruned-CE"]["avg_tok_per_sec"]
        ce_vram = results["C4v4-Pruned-CE"]["peak_vram_mb"]
        ce_sec = results["C4v4-Pruned-CE"]["elapsed_sec"]
        verdict["c4v4_ce_val_ppl"] = ce_ppl
        for bname, short in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bname in results:
                bppl = results[bname]["final"]["val_ppl"]
                btps = results[bname]["avg_tok_per_sec"]
                bvram = results[bname]["peak_vram_mb"]
                verdict[f"c4v4_ce_vs_{short}_ppl_pct"] = round(100.0 * (ce_ppl - bppl) / max(bppl, 1e-6), 2)
                verdict[f"c4v4_ce_vs_{short}_speed_ratio"] = round(ce_tps / max(btps, 1e-6), 3)
                verdict[f"c4v4_ce_vs_{short}_vram_pct"] = round(100.0 * (ce_vram - bvram) / max(bvram, 1e-6), 2) if bvram > 0 else 0.0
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
        "experiment": "Exp6_v4_FineWeb_Backbone_Showdown",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"],
                "grouped_mm_layers": v["grouped_mm_layers"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_vram_mb": v["peak_vram_mb"],
                "final": v["final"],
                "history": _compact_history(v["history"]),
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
