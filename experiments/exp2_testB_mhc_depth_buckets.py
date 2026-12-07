"""Experiment 2 v4 (Kill-Tests B & D): Fast Aux-Loss-Free 4-Lane mHC + Depth Buckets (1-4 Hop).

Fixes both Round-3 Exp 2 issues:
    1. Disables `SIGReg` (`0.10`) & `world_loss` (`0.05`) BY DEFAULT (`--enable-aux-losses` opt-in)
       so dense auxiliary losses across 128 tokens no longer drown CE on 12/128 sparse queries.
    2. Bumps default `--batch-size 256` (up from 64, which used only 1.88 GB VRAM and stalled on
       CPU kernel dispatch!) and adds `--compile` + fast single-seed screening default (`--seeds 42`,
       expandable to `42,43,44` once `C4-Uniform-4Loops` clears >50% on 2-4 hop).

Usage on Colab L4 (~6-10 min for 1 seed, ~20-30 min for 3 seeds):
    python experiments/exp2_testB_mhc_depth_buckets.py --preset reasoning --steps 1500 --batch-size 256 --seeds 42
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import (
    compute_mean_std,
    cosine_lr,
    enable_fast_cuda_math,
    get_autocast_dtype,
    get_best_device,
    make_optimizer,
    save_result_summary,
)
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
    mono_gains: List[float] = []

    for _ in range(n_batches):
        x, y, ans_pos, q_hops = gen.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=model.cfg.use_world_model)
        else:
            out = model(x, targets=y, return_diagnostics=model.cfg.use_world_model)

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
    all_acc: List[float] = []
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
    eval_batches: int,
    device: torch.device,
    compile_model: bool = False,
) -> Dict[str, Any]:
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    raw_model = model.to(device)
    run_model: torch.nn.Module = raw_model
    if compile_model and device.type == "cuda":
        try:
            run_model = torch.compile(raw_model, dynamic=False)
        except Exception as exc:
            print(f"[{name}] torch.compile failed ({exc}); running eager.")

    opt = make_optimizer(raw_model, lr=lr, weight_decay=0.02)
    warmup = max(20, steps // 10)
    log_every = max(steps // 4, 1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_elapsed = 0.0
    total_tokens = 0
    t_seg = time.perf_counter()

    raw_model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        x, y, _, _ = train_gen.next_batch(batch_size, device)
        total_tokens += x.numel()
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)
        else:
            out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        raw_model.post_optimizer_step(return_metrics=False)

        if (step + 1) % log_every == 0 or step == steps - 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed += time.perf_counter() - t_seg
            ev = eval_by_hop(raw_model, val_gen, batch_size=batch_size, n_batches=min(4, eval_batches), device=device)
            print(
                f"[{name}] step {step+1}/{steps} ({train_elapsed:.0f}s) | ce={out.ce_loss.item():.3f} "
                f"| mean={ev['acc_mean']:.1f}% (1h={ev['acc_1hop']:.0f}%, 2h={ev['acc_2hop']:.0f}%, "
                f"3h={ev['acc_3hop']:.0f}%, 4h={ev['acc_4hop']:.0f}%)"
            )
            raw_model.train()
            t_seg = time.perf_counter()

    final_ev = eval_by_hop(raw_model, val_gen, batch_size=batch_size, n_batches=eval_batches, device=device)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    return {
        "params": count_parameters(raw_model),
        "elapsed_sec": round(train_elapsed, 2),
        "tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "eval": final_ev,
    }


def _aggregate_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    eval_keys = list(seed_runs[0]["eval"].keys())
    agg_eval = {k: compute_mean_std([float(r["eval"][k]) for r in seed_runs]) for k in eval_keys}
    return {
        "params": seed_runs[0]["params"],
        "n_seeds": len(seed_runs),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in seed_runs) / len(seed_runs), 2),
        "avg_tok_per_sec": round(sum(r["tok_per_sec"] for r in seed_runs) / len(seed_runs), 1),
        "max_peak_vram_mb": round(max(r["peak_vram_mb"] for r in seed_runs), 1),
        "eval_summary": agg_eval,
        "per_seed": [{"seed": r["seed"], "eval": r["eval"], "elapsed_sec": r["elapsed_sec"]} for r in seed_runs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2 v4 (Kill-Tests B & D): Aux-Loss-Free mHC + Depth Buckets")
    parser.add_argument("--preset", choices=["tiny", "reasoning", "micro"], default="reasoning")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--enable-aux-losses", action="store_true", help="Re-enable SIGReg/WM (OFF by default to prevent sparse-task interference)")
    parser.add_argument("--trm-detach", action="store_true", help="Enable TRM detached loops instead of 4-step BPTT")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds (use 42 for fast screen, 42,43,44 to confirm)")
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/exp2_v4_testB_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    def mk(**kw):
        fn = {"tiny": c4_tiny, "reasoning": c4_reasoning, "micro": c4_micro}[args.preset]
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            phase=2,
            use_engram=False,
            use_dynamic_chunking=False,
            chunking_mode="none",
            use_ulacet_memory=False,
            use_sigreg=args.enable_aux_losses,
            use_world_model=args.enable_aux_losses,
            trm_detached_loops=args.trm_detach,
            loop_target_fracs=(1.0, 0.70, 0.50, 0.35),
            **kw,
        )

    arms = [
        ("Loop1-Control", mk(max_loops=1, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Uniform-4Loops", mk(max_loops=4, depth_routing_mode="uniform", use_mhc=True)),
        ("C4-Random-Depth-Control", mk(max_loops=4, depth_routing_mode="random", use_mhc=True)),
        ("C4-Learned-MoR", mk(max_loops=4, depth_routing_mode="learned_mor", use_mhc=True)),
        ("C4-GapBucketed-mHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=True)),
        ("C4-GapBucketed-NoMHC", mk(max_loops=4, depth_routing_mode="predictive_gap", use_mhc=False)),
    ]

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, cfg in arms:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        seed_runs: List[Dict[str, Any]] = []
        for s in seeds:
            torch.manual_seed(s)
            train_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, n_nodes=16, n_queries=12, seed=s)
            val_gen = MultiHopReasoningGenerator(vocab_size=vocab_size, seq_len=args.seq_len, n_nodes=16, n_queries=12, seed=s + 500)
            model = Continuum4Model(cfg)
            pc = count_parameters(model)
            print(f"\n--- Arm: {name} | seed={s} | active={pc['active_neural_params']/1e6:.2f}M | aux={args.enable_aux_losses} (chance=6.25%) ---")
            r = train_reasoning_arm(
                f"{name}[s{s}]", model, train_gen, val_gen,
                args.steps, args.batch_size, args.lr, args.eval_batches, device, compile_model=args.compile,
            )
            r["seed"] = s
            seed_runs.append(r)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results[name] = _aggregate_seeds(seed_runs)

    req = ("Loop1-Control", "C4-Uniform-4Loops", "C4-Random-Depth-Control", "C4-Learned-MoR", "C4-GapBucketed-mHC", "C4-GapBucketed-NoMHC")
    if all(k in results for k in req):
        m = lambda k, field="acc_mean": results[k]["eval_summary"][field]["mean"]
        gap_acc, uni_acc, loop1_acc = m("C4-GapBucketed-mHC"), m("C4-Uniform-4Loops"), m("Loop1-Control")
        rand_acc, mor_acc, nomhc_acc = m("C4-Random-Depth-Control"), m("C4-Learned-MoR"), m("C4-GapBucketed-NoMHC")

        pass_grok = uni_acc >= 25.0
        pass_d = (gap_acc - loop1_acc) >= 3.0
        pass_rand = (gap_acc - rand_acc) > 0.0
        pass_b = (gap_acc - mor_acc) >= -2.0
        verdict: Dict[str, Any] = {
            "test": "Test_B_and_D_mHC_GapBucketed_Depth_v4",
            "seeds": seeds,
            "aux_losses_enabled": args.enable_aux_losses,
            "chance_acc_pct": 6.25,
            "uniform4_grokked_gt_25pct": pass_grok,
            "uniform4_vs_loop1_gain_pts": round(uni_acc - loop1_acc, 2),
            "gap_vs_loop1_gain_pts": round(gap_acc - loop1_acc, 2),
            "gap_vs_random_depth_pts": round(gap_acc - rand_acc, 2),
            "gap_vs_learned_mor_pts": round(gap_acc - mor_acc, 2),
            "mhc_vs_nomhc_pts": round(gap_acc - nomhc_acc, 2),
            "gap_hard_3_4hop_vs_loop1_pts": round(
                m("C4-GapBucketed-mHC", "acc_hard_3_4hop") - m("Loop1-Control", "acc_hard_3_4hop"), 2
            ),
            "passed_test_D_no_dead_compute": pass_d,
            "passed_beats_random_depth": pass_rand,
            "passed_test_B_gap_competitive_with_mor": pass_b,
            "passed_all": pass_grok and pass_d and pass_rand and pass_b,
        }
    else:
        verdict = {"test": "Test_B_and_D_mHC_GapBucketed_Depth_v4", "status": "partial_run", "completed_arms": list(results.keys())}

    summary = {
        "experiment": "Exp2_v4_KillTestB_D_mHC_Recurrence",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
