"""Experiment 1 (Kill-Test A): Collapse-Free SIGReg World Manifold vs. Cross-Entropy Compatibility.

Compares 4 iso-active-parameter arms on real text (TinyStories / FineWeb-Edu):
    1. Baseline-MoE: Standard RoPE Transformer + Aux-Loss-Free MoE (control)
    2. C4-Phase1-NoSIGReg: Tier 0 (Engram + KDA + Dynamic Chunking) + Core, CE only
    3. C4-Phase1-SIGReg-WM: Full Phase 1 (+ Multi-Horizon World Model + SIGReg)
    4. C4-Phase1-DetachedAdapter: Pre-built backup pivot arm (detaches CE grad at concept boundary)

Kill Criterion:
    PASS if C4-Phase1-SIGReg-WM maintains effective_rank_ratio >= 0.40 (no collapse) AND
    val perplexity degradation vs C4-Phase1-NoSIGReg is <= 3.0%.

Typical Colab L4 Runtime (~0.6 - 0.9 Compute Units):
    python experiments/exp1_testA_manifold_vs_ce.py --dataset tinystories --steps 600 --batch-size 16 --seq-len 512
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import get_best_device, save_result_summary, train_language_model
from continuum4.config import baseline_micro, c4_micro, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters, evaluate_test_a_verdict
from continuum4.model import BaselineMoEModel, Continuum4Model


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1 (Kill-Test A): SIGReg vs Cross-Entropy")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="tinystories")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    parser.add_argument("--out", type=str, default="runs/exp1_testA_summary.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257

    print(f"Running Experiment 1 (Kill-Test A) on device={device} | preset={args.preset} | dataset={args.dataset}")
    train_b, val_b = make_text_batchers(
        dataset=args.dataset, seq_len=args.seq_len, vocab_size=vocab_size, seed=args.seed
    )

    if args.preset == "tiny":
        base_cfg = baseline_micro(
            vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128
        )
        make_c4 = lambda **kw: c4_tiny(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1, **kw)
    else:
        base_cfg = baseline_micro(vocab_size=vocab_size, max_seq_len=args.seq_len)
        make_c4 = lambda **kw: c4_micro(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1, **kw)

    arms = [
        ("Baseline-MoE", BaselineMoEModel(base_cfg)),
        ("C4-Phase1-NoSIGReg", Continuum4Model(make_c4(use_sigreg=False, use_world_model=False))),
        ("C4-Phase1-SIGReg-WM", Continuum4Model(make_c4(use_sigreg=True, use_world_model=True))),
        (
            "C4-Phase1-DetachedAdapter",
            Continuum4Model(make_c4(use_sigreg=True, use_world_model=True, detach_ce_at_concept=True)),
        ),
    ]

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results = {}
    for name, model in arms:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            del model
            continue
        torch.manual_seed(args.seed)
        params = count_parameters(model)
        print(
            f"\n--- Arm: {name} | total={params['total_params']/1e6:.2f}M "
            f"| neural_hbm={params['neural_hbm_params']/1e6:.2f}M "
            f"| active={params['active_neural_params']/1e6:.2f}M ---"
        )
        res = train_language_model(
            model=model,
            train_batcher=train_b,
            val_batcher=val_b,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_every=args.eval_every,
            device=device,
            label=name,
            compile_model=args.compile,
        )
        res["params"] = params
        results[name] = res
        # Free VRAM cleanly between arms
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if all(k in results for k in ("Baseline-MoE", "C4-Phase1-NoSIGReg", "C4-Phase1-SIGReg-WM")):
        verdict = evaluate_test_a_verdict(
            baseline_val_ppl=results["Baseline-MoE"]["final"]["val_ppl"],
            c4_nosig_val_ppl=results["C4-Phase1-NoSIGReg"]["final"]["val_ppl"],
            c4_sigreg_val_ppl=results["C4-Phase1-SIGReg-WM"]["final"]["val_ppl"],
            c4_sigreg_eff_rank_ratio=results["C4-Phase1-SIGReg-WM"]["final"].get("effective_rank_ratio", 0.0),
        )
    else:
        verdict = {"test": "Test_A_SIGReg_vs_CE", "status": "partial_run", "completed_arms": list(results.keys())}

    summary = {
        "experiment": "Exp1_KillTestA_SIGReg_vs_CE",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": {k: {"params": v["params"], "final": v["final"], "elapsed_sec": v["elapsed_sec"], "peak_vram_mb": v["peak_vram_mb"]} for k, v in results.items()},
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
