"""Experiment 3 v4 (Kill-Test C): Fast Aux-Loss-Free Single-Query uLaCET-MoE Recall.

Fixes Round-3 Exp 3 bottlenecks and incorporates Round-3's 3-seed finding (`FullTarget` beat
`GAP` on 3/3 seeds: 17.8% vs 8.2% single-query cross-chunk accuracy):
    1. Disables `SIGReg` (`0.10`) & `world_loss` (`0.05`) BY DEFAULT (`--enable-aux-losses` opt-in)
       so auxiliary losses don't drown 8/512 (1.56%) sparse key->value retrieval targets.
    2. Bumps default `--batch-size 64` (better L4 utilization) and defaults to `--seeds 42`
       for fast screening (pass `--seeds 42,43,44` to confirm any winner!).
    3. Tests `C4-uLaCET-FullTarget-DeepWrite` (cross-depth uTTT write WITHOUT noisy `GAP` subtraction)
       alongside `FullAttn-UpperBound`, `C4-NoFastMem`, `C4-uLaCET-FullTarget`, and `C4-uLaCET-GAP`.

Ceilings (N=8 needles, V=32 values):
    - Uniform guessing:                       3.125%  (in_bag ~ 22.43%)
    - Exact bag-of-values (zero key binding): 15.234% (in_bag = 100%)
    - Dense 8q elimination (H_8/8):           33.97%  (applies ONLY to dense 8q, NOT single-query!)

Usage on Colab L4 (~10-15 min for 1 screening seed):
    python experiments/exp3_testC_ulacet_long_context.py --preset reasoning --steps 1500 --batch-size 64 --seeds 42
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
from continuum4.data import MultiChunkRulerGenerator
from continuum4.diagnostics import count_parameters
from continuum4.model import Continuum4Model


@torch.no_grad()
def eval_seam_profile(
    model: Continuum4Model,
    gen: MultiChunkRulerGenerator,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    single_query_only: bool = False,
) -> Dict[str, float]:
    model.eval()
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    correct_z = [0, 0, 0, 0]
    total_z = [0, 0, 0, 0]
    in_bag_hits = 0
    in_bag_total = 0
    state_mb = 0.0

    for _ in range(n_batches):
        x, y, ans_pos, zones, seen_vals = gen.next_batch(
            batch_size, device, single_query_only=single_query_only, return_seen_vals=True
        )
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=False, return_concepts_only=True)
        else:
            out = model(x, targets=y, return_diagnostics=False, return_concepts_only=True)

        b_idx = torch.arange(x.size(0), device=device).unsqueeze(1).expand_as(ans_pos)
        preds = out.logits[b_idx, ans_pos].argmax(dim=-1)
        gold = y[b_idx, ans_pos]
        hits = preds == gold
        in_bag = (preds.unsqueeze(-1) == seen_vals.unsqueeze(1)).any(dim=-1)
        in_bag_hits += int(in_bag.sum().item())
        in_bag_total += int(in_bag.numel())

        for z in range(4):
            zm = zones == z
            correct_z[z] += int((hits & zm).sum().item())
            total_z[z] += int(zm.sum().item())
        if "fast_state_mb_per_seq" in out.metrics:
            state_mb = out.metrics["fast_state_mb_per_seq"]

    prefix = "sq_" if single_query_only else ""
    res: Dict[str, float] = {}
    accs: List[float] = []
    for z, zname in enumerate(gen.ZONE_NAMES):
        acc = 100.0 * correct_z[z] / max(total_z[z], 1)
        res[f"{prefix}acc_{zname}"] = round(acc, 2)
        accs.append(acc)

    res[f"{prefix}acc_mean"] = round(sum(accs) / 4.0, 2)
    res[f"{prefix}acc_cross_chunk_mean"] = round((accs[0] + accs[1] + accs[2]) / 3.0, 2)
    res[f"{prefix}seam_drop_pts"] = round(res[f"{prefix}acc_near_chunk3"] - res[f"{prefix}acc_seam_chunk2"], 2)
    res[f"{prefix}in_bag_rate"] = round(100.0 * in_bag_hits / max(in_bag_total, 1), 2)
    if not single_query_only:
        res["fast_state_mb_per_seq"] = round(state_mb, 3)
    return res


def train_ruler_arm(
    name: str,
    model: Continuum4Model,
    train_gen: MultiChunkRulerGenerator,
    val_gen_dense: MultiChunkRulerGenerator,
    val_gen_sq: MultiChunkRulerGenerator,
    steps: int,
    batch_size: int,
    lr: float,
    eval_batches: int,
    sq_eval_batches: int,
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

        x, y, _, _ = train_gen.next_batch(batch_size, device, single_query_only=False)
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
            ev = eval_seam_profile(raw_model, val_gen_dense, batch_size=batch_size, n_batches=min(4, eval_batches), device=device, single_query_only=False)
            sq = eval_seam_profile(raw_model, val_gen_sq, batch_size=batch_size, n_batches=min(8, sq_eval_batches), device=device, single_query_only=True)
            print(
                f"[{name}] step {step+1}/{steps} ({train_elapsed:.0f}s) | ce={out.ce_loss.item():.3f} "
                f"| dense_x={ev['acc_cross_chunk_mean']:.1f}% "
                f"| sq_x={sq['sq_acc_cross_chunk_mean']:.1f}% (near={sq['sq_acc_near_chunk3']:.0f}%, in_bag={sq['sq_in_bag_rate']:.0f}%) "
                f"| state={ev['fast_state_mb_per_seq']:.2f}MB"
            )
            raw_model.train()
            t_seg = time.perf_counter()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    final_dense = eval_seam_profile(raw_model, val_gen_dense, batch_size=batch_size, n_batches=eval_batches, device=device, single_query_only=False)
    final_sq = eval_seam_profile(raw_model, val_gen_sq, batch_size=batch_size, n_batches=sq_eval_batches, device=device, single_query_only=True)
    return {
        "params": count_parameters(raw_model),
        "elapsed_sec": round(train_elapsed, 2),
        "tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "eval_dense_8q": final_dense,
        "eval_single_query": final_sq,
    }


def _aggregate_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    d_keys = list(seed_runs[0]["eval_dense_8q"].keys())
    sq_keys = list(seed_runs[0]["eval_single_query"].keys())
    return {
        "params": seed_runs[0]["params"],
        "n_seeds": len(seed_runs),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in seed_runs) / len(seed_runs), 2),
        "avg_tok_per_sec": round(sum(r["tok_per_sec"] for r in seed_runs) / len(seed_runs), 1),
        "max_peak_vram_mb": round(max(r["peak_vram_mb"] for r in seed_runs), 1),
        "eval_single_query_summary": {k: compute_mean_std([float(r["eval_single_query"][k]) for r in seed_runs]) for k in sq_keys},
        "eval_dense_8q_summary": {k: compute_mean_std([float(r["eval_dense_8q"][k]) for r in seed_runs]) for k in d_keys},
        "per_seed": [
            {
                "seed": r["seed"],
                "eval_single_query": r["eval_single_query"],
                "eval_dense_8q": r["eval_dense_8q"],
                "elapsed_sec": r["elapsed_sec"],
            }
            for r in seed_runs
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3 v4 (Kill-Test C): Aux-Loss-Free Single-Query uLaCET Recall")
    parser.add_argument("--preset", choices=["tiny", "reasoning", "micro"], default="reasoning")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--sq-eval-batches", type=int, default=16, help="16 * 64 = 1024 single-query samples")
    parser.add_argument("--enable-aux-losses", action="store_true", help="Re-enable SIGReg/WM (OFF by default)")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seeds", type=str, default="42", help="Use 42 for fast screen, 42,43,44 to confirm")
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--out", type=str, default="runs/exp3_v4_testC_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256
    chunk_len = args.seq_len // 4
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    ref_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=0)
    uniform_chance = round(100.0 / ref_gen.n_values, 3)
    bag_ceiling = round(ref_gen.bag_of_values_ceiling_pct(), 3)
    uniform_in_bag = round(100.0 * (1.0 - ((ref_gen.n_values - 1.0) / ref_gen.n_values) ** ref_gen.n_needles), 2)
    h_n = sum(1.0 / k for k in range(1, ref_gen.n_needles + 1))
    elim_ceiling = round(100.0 * h_n / ref_gen.n_needles, 2)

    def mk(**kw):
        fn = {"tiny": c4_tiny, "reasoning": c4_reasoning, "micro": c4_micro}[args.preset]
        defaults = dict(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            use_engram=False,
            use_dynamic_chunking=False,
            chunking_mode="none",
            chunk_core_always=True,
            fast_chunk_concepts=chunk_len,
            codec_swa_window=64,
            max_loops=1,
            use_sigreg=args.enable_aux_losses,
            use_world_model=args.enable_aux_losses,
        )
        defaults.update(kw)
        return fn(**defaults)

    arms = [
        ("FullAttn-UpperBound", mk(phase=2, chunk_core_always=False, use_ulacet_memory=False)),
        ("C4-NoFastMem", mk(phase=2, chunk_core_always=True, use_ulacet_memory=False)),
        ("C4-uLaCET-FullTarget", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False, fast_deep_write=False)),
        ("C4-uLaCET-FullTarget-DeepWrite", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False, fast_deep_write=True)),
        ("C4-uLaCET-GAP", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=True, fast_deep_write=False)),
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
            train_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=s)
            val_dense = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=s + 500)
            val_sq = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=s + 1500)
            model = Continuum4Model(cfg)
            pc = count_parameters(model)
            print(
                f"\n--- Arm: {name} | seed={s} | active={pc['active_neural_params']/1e6:.2f}M "
                f"| aux={args.enable_aux_losses} | chunk={chunk_len} (bag_ceil={bag_ceiling:.2f}%) ---"
            )
            r = train_ruler_arm(
                f"{name}[s{s}]", model, train_gen, val_dense, val_sq,
                args.steps, args.batch_size, args.lr, args.eval_batches, args.sq_eval_batches,
                device, compile_model=args.compile,
            )
            r["seed"] = s
            seed_runs.append(r)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results[name] = _aggregate_seeds(seed_runs)

    ulacet_candidates = [
        k for k in ("C4-uLaCET-FullTarget", "C4-uLaCET-FullTarget-DeepWrite", "C4-uLaCET-GAP")
        if k in results
    ]
    if "C4-NoFastMem" in results and ulacet_candidates:
        sq_m = lambda k, f="sq_acc_cross_chunk_mean": results[k]["eval_single_query_summary"][f]["mean"]
        nofast_sq = sq_m("C4-NoFastMem")
        best_arm = max(ulacet_candidates, key=lambda k: sq_m(k))
        best_sq = sq_m(best_arm)
        best_in_bag = sq_m(best_arm, "sq_in_bag_rate")
        fa_sq = sq_m("FullAttn-UpperBound") if "FullAttn-UpperBound" in results else None

        verdict: Dict[str, Any] = {
            "test": "Test_C_uLaCET_ConfoundFree_SingleQuery_v4",
            "seeds": seeds,
            "aux_losses_enabled": args.enable_aux_losses,
            "ceilings": {
                "uniform_chance_pct": uniform_chance,
                "bag_of_values_ceiling_pct": bag_ceiling,
                "uniform_in_bag_chance_pct": uniform_in_bag,
                "dense_8q_elimination_ceiling_pct": elim_ceiling,
            },
            "full_attn_sq_cross_chunk_pct": fa_sq,
            "full_attn_converged_ge_70pct": (fa_sq >= 70.0) if fa_sq is not None else None,
            "nofast_sq_cross_chunk_pct": nofast_sq,
            "best_ulacet_arm": best_arm,
            "best_ulacet_sq_cross_chunk_pct": best_sq,
            "best_ulacet_sq_in_bag_rate_pct": best_in_bag,
            "best_vs_nofast_sq_pts": round(best_sq - nofast_sq, 2),
            "best_vs_bag_ceiling_sq_pts": round(best_sq - bag_ceiling, 2),
            "passed_above_22pct_bag_threshold": best_sq > 22.0,
            "passed_strict_40pct_bar": best_sq >= 40.0,
            "passed_beats_nofast_by_5pts": (best_sq - nofast_sq) >= 5.0,
            "passed": (best_sq > 22.0) and ((best_sq - nofast_sq) >= 5.0),
        }
    else:
        verdict = {"test": "Test_C_uLaCET_ConfoundFree_SingleQuery_v4", "status": "partial_run", "completed_arms": list(results.keys())}

    summary = {
        "experiment": "Exp3_v4_KillTestC_uLaCET_LongContext",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
