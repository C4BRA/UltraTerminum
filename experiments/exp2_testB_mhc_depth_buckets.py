"""Experiment 2 (Kill-Tests B & D): 4-Lane mHC Recurrence + Predictive-Gap Depth Buckets.

Tests Pillar 2 + Pillar 4 on variable-hop pointer-chasing reasoning (1-hop to 4-hop):
    1. Loop1-Control: C4 with max_loops=1 (no depth recursion)
    2. C4-Uniform-4Loops: 4-Lane mHC looped K=4 uniformly (upper-bound depth compute)
    3. C4-Learned-MoR: 4-Lane mHC with learned MoR depth router (~1.875x avg loops)
    4. C4-GapBucketed-mHC: Continuum-4 proposed Predictive-Gap depth buckets (~1.875x avg loops)
    5. C4-GapBucketed-NoMHC: Ablation stripping 4-lane Birkhoff mHC (testing stability/gain of mHC)

Evaluates accuracy broken down by hop depth (1-hop, 2-hop, 3-hop, 4-hop) plus
loop monotonic improvement delta (Test D: dead-compute check).

Typical Colab L4 Runtime (~0.5 - 0.8 Compute Units):
    python experiments/exp2_testB_mhc_depth_buckets.py --steps 800 --batch-size 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import cosine_lr, get_autocast_dtype, get_best_device, make_optimizer, save_result_summary
from continuum4.config import c4_micro, c4_tiny
from continuum4.data import MultiHopReasoningGenerator
from continuum4.diagnostics import count_parameters
from continuum4.model import Continuum4Model


@torch.no_grad()
def eval_by_hop(
    model: Continuum4Model,
    gen: MultiHopReasoningGenerator,
    batch_size: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    amp_dtype = get_autocast_dtype(device)
    scores: Dict[str, float] = {}
    all_acc = []
    mono_gains = []

    for hops in range(gen.min_hops, gen.max_hops + 1):
        correct = 0
        total = 0
        for _ in range(n_batches):
            x, y, ans_pos = gen.next_batch(batch_size, device, fixed_hops=hops)
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(x, targets=y, return_diagnostics=True)
            else:
                out = model(x, targets=y, return_diagnostics=True)

            b_idx = torch.arange(x.size(0), device=device)
            preds = out.logits[b_idx, ans_pos].argmax(dim=-1)
            gold = y[b_idx, ans_pos]
            correct += int((preds == gold).sum().item())
            total += x.size(0)
            if "loop_monotonic_gain" in out.metrics:
                mono_gains.append(out.metrics["loop_monotonic_gain"])

        acc = 100.0 * correct / max(total, 1)
        scores[f"acc_{hops}hop"] = round(acc, 2)
        all_acc.append(acc)

    scores["acc_mean"] = round(sum(all_acc) / max(len(all_acc), 1), 2)
    scores["loop_monotonic_gain"] = round(sum(mono_gains) / max(len(mono_gains), 1), 5) if mono_gains else 0.0
    return scores


def train_reasoning_arm(
    name: str,
    model: Continuum4Model,
    train_gen: MultiHopReasoningGenerator,
    val_gen: MultiHopReasoningGenerator,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Dict[str, object]:
    amp_dtype = get_autocast_dtype(device)
    model = model.to(device)
    opt = make_optimizer(model, lr=lr, weight_decay=0.05)
    warmup = max(30, steps // 10)
    t0 = time.perf_counter()

    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        x, y, _ = train_gen.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y)
        else:
            out = model(x, targets=y)

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.post_optimizer_step()

        if (step + 1) % max(steps // 4, 1) == 0 or step == steps - 1:
            ev = eval_by_hop(model, val_gen, batch_size=batch_size, n_batches=6, device=device)
            print(
                f"[{name}] step {step+1}/{steps} | ce={out.ce_loss.item():.3f} "
                f"| mean={ev['acc_mean']:.1f}% (1h={ev['acc_1hop']:.0f}%, 2h={ev['acc_2hop']:.0f}%, "
                f"3h={ev['acc_3hop']:.0f}%, 4h={ev['acc_4hop']:.0f}%)"
            )
            model.train()

    final_ev = eval_by_hop(model, val_gen, batch_size=batch_size, n_batches=12, device=device)
    elapsed = time.perf_counter() - t0
    return {
        "params": count_parameters(model),
        "elapsed_sec": round(elapsed, 2),
        "eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2 (Kill-Tests B & D): mHC + Gap-Bucketed Recurrence")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=160)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="runs/exp2_testB_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256
    train_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed)
    val_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed + 500)

    def mk(**kw):
        fn = c4_tiny if args.preset == "tiny" else c4_micro
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            phase=2,
            use_dynamic_chunking=False,  # Isolate Pillar 2 + Pillar 4 cleanly on exact graph reasoning tokens
            use_ulacet_memory=False,
            engram_table_size=2048,
            **kw,
        )

    arms = [
        ("Loop1-Control", mk(max_loops=1, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Uniform-4Loops", mk(max_loops=4, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Learned-MoR", mk(max_loops=4, depth_routing_mode="learned_mor", use_mhc=True)),
        ("C4-GapBucketed-mHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=True)),
        ("C4-GapBucketed-NoMHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=False)),
    ]

    results = {}
    for name, cfg in arms:
        torch.manual_seed(args.seed)
        model = Continuum4Model(cfg)
        print(f"\n--- Arm: {name} ---")
        results[name] = train_reasoning_arm(name, model, train_gen, val_gen, args.steps, args.batch_size, args.lr, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gap_acc = results["C4-GapBucketed-mHC"]["eval"]["acc_mean"]
    loop1_acc = results["Loop1-Control"]["eval"]["acc_mean"]
    mor_acc = results["C4-Learned-MoR"]["eval"]["acc_mean"]
    nomhc_acc = results["C4-GapBucketed-NoMHC"]["eval"]["acc_mean"]

    verdict = {
        "test": "Test_B_and_D_mHC_GapBucketed_Depth",
        "gap_vs_loop1_gain_pts": round(gap_acc - loop1_acc, 2),
        "gap_vs_learned_mor_pts": round(gap_acc - mor_acc, 2),
        "mhc_vs_nomhc_pts": round(gap_acc - nomhc_acc, 2),
        "passed_test_D_no_dead_compute": (gap_acc - loop1_acc) >= 1.0,
        "passed_test_B_gap_competitive_with_mor": (gap_acc - mor_acc) >= -1.0,
    }

    summary = {
        "experiment": "Exp2_KillTestB_D_mHC_Recurrence",
        "device": str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
