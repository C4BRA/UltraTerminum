"""Experiment 2 (Kill-Tests B & D): 4-Lane mHC Recurrence + Predictive-Gap Depth Buckets.

Mechanistic test of Pillar 2 + Pillar 4 using dense multi-query pointer chasing (12 queries
per sequence across 1-, 2-, 3-, and 4-hop paths on a 16-node permutation graph; chance=6.25%):
    - Uses compact 1-core-layer `reasoning` preset (~2.7M active params) so Loop-1 is
      depth-limited on 3-4 hop composition while K=4 loops can compose multi-hop chains!
    - Arms:
        1. Loop1-Control: max_loops=1 (no depth recursion)
        2. C4-Uniform-4Loops: 4-Lane mHC looped K=4 uniformly (upper-bound depth compute)
        3. C4-Learned-MoR: 4-Lane mHC with learned MoR depth router (~1.875x avg loops)
        4. C4-GapBucketed-mHC: Continuum-4 proposed Predictive-Gap depth buckets
        5. C4-GapBucketed-NoMHC: Ablation stripping 4-lane Birkhoff mHC

Fits in <1.5 GB VRAM and runs in ~4 min on L4 (~8 min on T4):
    python experiments/exp2_testB_mhc_depth_buckets.py --preset reasoning --steps 1200 --batch-size 64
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

from common import cosine_lr, enable_fast_cuda_math, get_autocast_dtype, get_best_device, make_optimizer, save_result_summary
from continuum4.config import c4_micro, c4_reasoning, c4_tiny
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
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    correct_by_hop = {h: 0 for h in range(gen.min_hops, gen.max_hops + 1)}
    total_by_hop = {h: 0 for h in range(gen.min_hops, gen.max_hops + 1)}
    mono_gains = []

    for _ in range(n_batches):
        x, y, ans_pos, q_hops = gen.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=True)
        else:
            out = model(x, targets=y, return_diagnostics=True)

        b_idx = torch.arange(x.size(0), device=device).unsqueeze(1).expand_as(ans_pos)
        preds = out.logits[b_idx, ans_pos].argmax(dim=-1)
        gold = y[b_idx, ans_pos]
        valid = gold != -100
        hits = (preds == gold) & valid

        for h in correct_by_hop:
            hm = (q_hops == h) & valid
            correct_by_hop[h] += int((hits & hm).sum().item())
            total_by_hop[h] += int(hm.sum().item())

        if "loop_monotonic_gain" in out.metrics:
            mono_gains.append(out.metrics["loop_monotonic_gain"])

    scores: Dict[str, float] = {}
    all_acc = []
    for h in sorted(correct_by_hop):
        acc = 100.0 * correct_by_hop[h] / max(total_by_hop[h], 1)
        scores[f"acc_{h}hop"] = round(acc, 2)
        all_acc.append(acc)

    scores["acc_mean"] = round(sum(all_acc) / max(len(all_acc), 1), 2)
    scores["acc_hard_3_4hop"] = round(0.5 * (scores.get("acc_3hop", 0.0) + scores.get("acc_4hop", 0.0)), 2)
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
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    model = model.to(device)
    opt = make_optimizer(model, lr=lr, weight_decay=0.02)
    warmup = max(40, steps // 10)
    log_every = max(steps // 4, 1)
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        x, y, _, _ = train_gen.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y)
        else:
            out = model(x, targets=y)

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.post_optimizer_step()

        if (step + 1) % log_every == 0 or step == steps - 1:
            ev = eval_by_hop(model, val_gen, batch_size=batch_size, n_batches=6, device=device)
            print(
                f"[{name}] step {step+1}/{steps} | ce={out.ce_loss.item():.3f} "
                f"| mean={ev['acc_mean']:.1f}% (1h={ev['acc_1hop']:.0f}%, 2h={ev['acc_2hop']:.0f}%, "
                f"3h={ev['acc_3hop']:.0f}%, 4h={ev['acc_4hop']:.0f}%)"
            )
            model.train()

    final_ev = eval_by_hop(model, val_gen, batch_size=batch_size, n_batches=16, device=device)
    elapsed = time.perf_counter() - t0
    return {
        "params": count_parameters(model),
        "elapsed_sec": round(elapsed, 2),
        "eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2 (Kill-Tests B & D): mHC + Gap-Bucketed Recurrence")
    parser.add_argument("--preset", choices=["tiny", "reasoning", "micro"], default="reasoning")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--trm-detach", action="store_true", help="Enable TRM detached loops instead of 4-step BPTT")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="runs/exp2_testB_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256
    train_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, n_nodes=16, n_queries=12, seed=args.seed)
    val_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, n_nodes=16, n_queries=12, seed=args.seed + 500)

    def mk(**kw):
        fn = {"tiny": c4_tiny, "reasoning": c4_reasoning, "micro": c4_micro}[args.preset]
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            phase=2,
            use_dynamic_chunking=False,
            use_ulacet_memory=False,
            trm_detached_loops=args.trm_detach,
            loop_target_fracs=(1.0, 0.70, 0.50, 0.35),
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
        pc = count_parameters(model)
        print(f"\n--- Arm: {name} | active={pc['active_neural_params']/1e6:.2f}M (chance=6.25%) ---")
        results[name] = train_reasoning_arm(name, model, train_gen, val_gen, args.steps, args.batch_size, args.lr, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gap_acc = results["C4-GapBucketed-mHC"]["eval"]["acc_mean"]
    uni_acc = results["C4-Uniform-4Loops"]["eval"]["acc_mean"]
    loop1_acc = results["Loop1-Control"]["eval"]["acc_mean"]
    mor_acc = results["C4-Learned-MoR"]["eval"]["acc_mean"]
    nomhc_acc = results["C4-GapBucketed-NoMHC"]["eval"]["acc_mean"]

    verdict = {
        "test": "Test_B_and_D_mHC_GapBucketed_Depth",
        "chance_acc_pct": 6.25,
        "uniform4_vs_loop1_gain_pts": round(uni_acc - loop1_acc, 2),
        "gap_vs_loop1_gain_pts": round(gap_acc - loop1_acc, 2),
        "gap_vs_learned_mor_pts": round(gap_acc - mor_acc, 2),
        "mhc_vs_nomhc_pts": round(gap_acc - nomhc_acc, 2),
        "passed_test_D_no_dead_compute": (gap_acc - loop1_acc) >= 3.0,
        "passed_test_B_gap_competitive_with_mor": (gap_acc - mor_acc) >= -2.0,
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
