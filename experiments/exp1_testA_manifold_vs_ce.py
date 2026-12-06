"""Experiment 1 v3 (Kill-Test A): SIGReg Lambda Sweep & mHC Lane-Split vs. Cross-Entropy.

Tests whether a calibrated SIGReg isotropic world manifold (`lambda` in {0.01, 0.03, 0.08}
or dedicated mHC Lane-1 isolation `sigreg_on_world_lane=True`) prevents JEPA dimensional
collapse WITHOUT degrading autoregressive cross-entropy perplexity > 3%.

All arms run on the EXACT same GPU, microbatch shape, single-pass token buffer
(`cached_train_tokens >= steps * batch_size * grad_accum * seq_len`), and paired RNG batch order.

Kill Criterion (per arm):
    PASS iff effective_rank_ratio >= 0.40 AND val_ppl degradation vs C4-Phase1-NoSIGReg <= 3.0%.

Typical Colab L4 Usage:
    python experiments/exp1_testA_manifold_vs_ce.py --dataset tinystories --steps 600 --batch-size 16 --grad-accum 2
    python experiments/exp1_testA_manifold_vs_ce.py --dataset fineweb_edu --steps 600 --sigreg-weights 0.01,0.03,0.08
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
from continuum4.config import baseline_micro, c4_micro, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters, evaluate_test_a_verdict
from continuum4.model import BaselineMoEModel, Continuum4Model


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1 v3 (Kill-Test A): SIGReg Sweep + Lane-Split")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="tinystories")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=25_000_000, help="Min cached train tokens (auto-raised for single-pass)")
    parser.add_argument("--world-weight", type=float, default=0.15)
    parser.add_argument("--sigreg-weights", type=str, default="0.01,0.03,0.08", help="Comma-separated SIGReg lambda sweep")
    parser.add_argument("--lane-split-weight", type=float, default=0.05, help="SIGReg weight for mHC Lane-1 split arm")
    parser.add_argument("--no-lane-split", action="store_true", help="Omit the C4-Phase1-LaneSplit arm")
    parser.add_argument("--include-detached", action="store_true", help="Also run backup DetachedAdapter arm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    parser.add_argument("--out", type=str, default="runs/exp1_testA_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm)

    print(
        f"Running Experiment 1 v3 (Kill-Test A) on device={device} | preset={args.preset} "
        f"| dataset={args.dataset} | tokens/arm={tokens_per_arm/1e6:.2f}M | buffer>={cached_req/1e6:.2f}M"
    )
    train_b, val_b = make_text_batchers(
        dataset=args.dataset,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        train_tokens=cached_req,
        seed=args.seed,
    )
    actual_cached = len(train_b.data) if hasattr(train_b, "data") else tokens_per_arm
    data_hygiene = {
        "tokens_per_arm": tokens_per_arm,
        "cached_train_tokens": int(actual_cached),
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "single_pass": tokens_per_arm <= actual_cached,
    }

    if args.preset == "tiny":
        base_cfg = baseline_micro(
            vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4,
            n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128,
        )
        make_c4 = lambda **kw: c4_tiny(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1, **kw)
    else:
        base_cfg = baseline_micro(vocab_size=vocab_size, max_seq_len=args.seq_len)
        make_c4 = lambda **kw: c4_micro(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1, **kw)

    arm_specs: List[Tuple[str, Any]] = [
        ("Baseline-MoE", lambda: BaselineMoEModel(base_cfg)),
        ("C4-Phase1-NoSIGReg", lambda: Continuum4Model(make_c4(use_sigreg=False, use_world_model=False))),
    ]
    sig_arm_names: List[str] = []
    for w in _parse_float_list(args.sigreg_weights):
        tag = f"C4-Phase1-SIGReg-w{w:g}"
        sig_arm_names.append(tag)
        arm_specs.append((
            tag,
            lambda _w=w: Continuum4Model(
                make_c4(use_sigreg=True, use_world_model=True, sigreg_loss_weight=_w, world_loss_weight=args.world_weight)
            ),
        ))
    if not args.no_lane_split:
        tag = f"C4-Phase1-LaneSplit-w{args.lane_split_weight:g}"
        sig_arm_names.append(tag)
        arm_specs.append((
            tag,
            lambda: Continuum4Model(
                make_c4(
                    use_sigreg=True,
                    use_world_model=True,
                    sigreg_on_world_lane=True,
                    sigreg_loss_weight=args.lane_split_weight,
                    world_loss_weight=args.world_weight,
                )
            ),
        ))
    if args.include_detached:
        tag = "C4-Phase1-DetachedAdapter-w0.03"
        sig_arm_names.append(tag)
        arm_specs.append((
            tag,
            lambda: Continuum4Model(
                make_c4(
                    use_sigreg=True,
                    use_world_model=True,
                    detach_ce_at_concept=True,
                    sigreg_loss_weight=0.03,
                    world_loss_weight=args.world_weight,
                )
            ),
        ))

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, factory in arm_specs:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        # Paired seed & batch order for variance-reduced apples-to-apples comparison
        torch.manual_seed(args.seed)
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)

        model = factory()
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
            eval_batches=args.eval_batches,
            device=device,
            label=name,
            compile_model=args.compile,
        )
        res["params"] = params
        results[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "C4-Phase1-NoSIGReg" in results:
        nosig_ppl = results["C4-Phase1-NoSIGReg"]["final"]["val_ppl"]
        nosig_rank = results["C4-Phase1-NoSIGReg"]["final"].get("effective_rank_ratio", 0.0)
        base_ppl = results["Baseline-MoE"]["final"]["val_ppl"] if "Baseline-MoE" in results else nosig_ppl

        arm_verdicts: Dict[str, Any] = {}
        passing: List[Tuple[float, str]] = []
        for tag in sig_arm_names:
            if tag not in results:
                continue
            sppl = results[tag]["final"]["val_ppl"]
            srank = results[tag]["final"].get("effective_rank_ratio", 0.0)
            v = evaluate_test_a_verdict(
                baseline_val_ppl=base_ppl,
                c4_nosig_val_ppl=nosig_ppl,
                c4_sigreg_val_ppl=sppl,
                c4_sigreg_eff_rank_ratio=srank,
            )
            v["rank_ratio_vs_nosig"] = round(srank / max(nosig_rank, 1e-6), 3) if nosig_rank > 0 else 0.0
            v["val_ppl"] = sppl
            arm_verdicts[tag] = v
            if v["passed"]:
                passing.append((sppl, tag))

        passing.sort()
        best_arm = passing[0][1] if passing else None
        verdict: Dict[str, Any] = {
            "test": "Test_A_SIGReg_vs_CE_v3",
            "passed": best_arm is not None,
            "best_passing_arm": best_arm,
            "nosig_val_ppl": nosig_ppl,
            "nosig_eff_rank_ratio": nosig_rank,
            "baseline_val_ppl": results["Baseline-MoE"]["final"]["val_ppl"] if "Baseline-MoE" in results else None,
            "arm_verdicts": arm_verdicts,
            "summary": (
                f"PASS: {best_arm} achieves eff_rank_ratio >= 0.40 with <= 3.0% PPL delta vs NoSIGReg."
                if best_arm is not None
                else "FAIL: No tested SIGReg arm satisfied both eff_rank_ratio >= 0.40 and <= 3.0% PPL delta vs NoSIGReg."
            ),
        }
    else:
        verdict = {"test": "Test_A_SIGReg_vs_CE_v3", "status": "partial_run", "completed_arms": list(results.keys())}

    summary = {
        "experiment": "Exp1_v3_KillTestA_SIGReg_Sweep_and_LaneSplit",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"],
                "final": v["final"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_vram_mb": v["peak_vram_mb"],
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
