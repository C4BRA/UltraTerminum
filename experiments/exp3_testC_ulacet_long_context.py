"""Experiment 3 v3 (Kill-Test C): Confound-Free uLaCET-MoE Chunk-Seam Associative Recall.

Fixes the Round-2 8-query process-of-elimination confound (H_8 / 8 = 33.97%) by evaluating
every trained arm on BOTH:
    1. Dense 8-query evaluation (for direct comparability with Round 2).
    2. STRICT SINGLE-QUERY evaluation (`single_query_only=True`): exactly ONE query at the
       start of the query block with ZERO prior revealed answers (100% in-distribution with
       query #0 of training sequences due to strict causality).
    3. `in_bag_rate` diagnostic: fraction of model predictions belonging to the sequence's
       8 seen value tokens (separates ungrounded guessing from bag-of-values memorization
       from genuine key -> value associative binding!).

Reference ceilings (N=8 needles, V=32 values):
    - Uniform guessing over 32 values:        3.125%  (in_bag_rate ~ 22.43%)
    - Exact bag-of-values (no key binding):  15.234%  (in_bag_rate = 100%)
    - Sequential 8-query elimination (H_8/8): 33.97%  (applies ONLY to dense 8q, NOT single-query!)

Arms (5):
    1. FullAttn-UpperBound: Global unchunked Tier-1 attention (sanity ceiling)
    2. C4-NoFastMem: Chunked Tier 1 + Tier 0 KDA only (no fast-weight pool)
    3. C4-uLaCET-FullTarget: uLaCET-MoE writing raw concept c_t
    4. C4-uLaCET-GAP-Muon-Elastic: Writing predictive gap e_t + Muon + Elastic Fisher
    5. C4-uLaCET-GAP-DeepWrite: Cross-depth uTTT write blending deep Lane 2 state (`fast_deep_write=True`)

Hard Kill-Criterion:
    PASS iff best uLaCET arm achieves `sq_acc_cross_chunk_mean > 22.0%` (clearly above the
    15.23% bag-of-values ceiling) AND beats `C4-NoFastMem` by >= +5.0 pts on single-query recall.

Usage on Colab L4:
    python experiments/exp3_testC_ulacet_long_context.py --preset reasoning --steps 1800 --seeds 42,43,44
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
                out = model(x, targets=y, return_diagnostics=True)
        else:
            out = model(x, targets=y, return_diagnostics=True)

        b_idx = torch.arange(x.size(0), device=device).unsqueeze(1).expand_as(ans_pos)
        preds = out.logits[b_idx, ans_pos].argmax(dim=-1)  # (B, Q)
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
) -> Dict[str, Any]:
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    model = model.to(device)
    opt = make_optimizer(model, lr=lr, weight_decay=0.02)
    warmup = max(20, steps // 10)
    log_every = max(steps // 4, 1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_elapsed = 0.0
    total_tokens = 0
    t_seg = time.perf_counter()
    model.train()

    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        x, y, _, _ = train_gen.next_batch(batch_size, device, single_query_only=False)
        total_tokens += x.numel()
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=False, need_logits=False)
        else:
            out = model(x, targets=y, return_diagnostics=False, need_logits=False)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.post_optimizer_step(return_metrics=False)

        if (step + 1) % log_every == 0 or step == steps - 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed += time.perf_counter() - t_seg
            ev = eval_seam_profile(model, val_gen_dense, batch_size=batch_size, n_batches=min(6, eval_batches), device=device, single_query_only=False)
            sq = eval_seam_profile(model, val_gen_sq, batch_size=batch_size, n_batches=min(12, sq_eval_batches), device=device, single_query_only=True)
            print(
                f"[{name}] step {step+1}/{steps} | ce={out.ce_loss.item():.3f} "
                f"| dense_x={ev['acc_cross_chunk_mean']:.1f}% "
                f"| sq_x={sq['sq_acc_cross_chunk_mean']:.1f}% (near={sq['sq_acc_near_chunk3']:.0f}%, in_bag={sq['sq_in_bag_rate']:.0f}%) "
                f"| state={ev['fast_state_mb_per_seq']:.2f}MB"
            )
            model.train()
            t_seg = time.perf_counter()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    final_dense = eval_seam_profile(model, val_gen_dense, batch_size=batch_size, n_batches=eval_batches, device=device, single_query_only=False)
    final_sq = eval_seam_profile(model, val_gen_sq, batch_size=batch_size, n_batches=sq_eval_batches, device=device, single_query_only=True)
    return {
        "params": count_parameters(model),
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
    parser = argparse.ArgumentParser(description="Experiment 3 v3 (Kill-Test C): Confound-Free uLaCET-MoE Recall")
    parser.add_argument("--preset", choices=["tiny", "reasoning", "micro"], default="reasoning")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--sq-eval-batches", type=int, default=32, help="Single-query eval batches (32*32=1024 queries)")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--out", type=str, default="runs/exp3_testC_summary.json")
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
            use_dynamic_chunking=False,
            chunking_mode="none",
            chunk_core_always=True,
            fast_chunk_concepts=chunk_len,
            codec_swa_window=64,
            max_loops=1,
        )
        defaults.update(kw)
        return fn(**defaults)

    arms = [
        ("FullAttn-UpperBound", mk(phase=2, chunk_core_always=False, use_ulacet_memory=False)),
        ("C4-NoFastMem", mk(phase=2, chunk_core_always=True, use_ulacet_memory=False)),
        ("C4-uLaCET-FullTarget", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False, fast_deep_write=False)),
        ("C4-uLaCET-GAP-Muon-Elastic", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=True, fast_deep_write=False)),
        ("C4-uLaCET-GAP-DeepWrite", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=True, fast_deep_write=True)),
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
                f"| chunk={chunk_len} (uniform={uniform_chance:.2f}%, bag_ceil={bag_ceiling:.2f}%) ---"
            )
            r = train_ruler_arm(
                f"{name}[s{s}]", model, train_gen, val_dense, val_sq,
                args.steps, args.batch_size, args.lr, args.eval_batches, args.sq_eval_batches, device,
            )
            r["seed"] = s
            seed_runs.append(r)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results[name] = _aggregate_seeds(seed_runs)

    ulacet_candidates = [
        k for k in ("C4-uLaCET-FullTarget", "C4-uLaCET-GAP-Muon-Elastic", "C4-uLaCET-GAP-DeepWrite")
        if k in results
    ]
    if "C4-NoFastMem" in results and ulacet_candidates:
        sq_m = lambda k, f="sq_acc_cross_chunk_mean": results[k]["eval_single_query_summary"][f]["mean"]
        nofast_sq = sq_m("C4-NoFastMem")
        best_arm = max(ulacet_candidates, key=lambda k: sq_m(k))
        best_sq = sq_m(best_arm)
        best_in_bag = sq_m(best_arm, "sq_in_bag_rate")
        pass_ceil = best_sq > 22.0
        pass_gap = (best_sq - nofast_sq) >= 5.0

        verdict: Dict[str, Any] = {
            "test": "Test_C_uLaCET_ConfoundFree_SingleQuery_v3",
            "seeds": seeds,
            "ceilings": {
                "uniform_chance_pct": uniform_chance,
                "bag_of_values_ceiling_pct": bag_ceiling,
                "uniform_in_bag_chance_pct": uniform_in_bag,
                "dense_8q_elimination_ceiling_pct": elim_ceiling,
            },
            "full_attn_sq_cross_chunk_pct": sq_m("FullAttn-UpperBound") if "FullAttn-UpperBound" in results else None,
            "nofast_sq_cross_chunk_pct": nofast_sq,
            "best_ulacet_arm": best_arm,
            "best_ulacet_sq_cross_chunk_pct": best_sq,
            "best_ulacet_sq_in_bag_rate_pct": best_in_bag,
            "best_vs_nofast_sq_pts": round(best_sq - nofast_sq, 2),
            "best_vs_bag_ceiling_sq_pts": round(best_sq - bag_ceiling, 2),
            "deepwrite_vs_gap_sq_pts": (
                round(sq_m("C4-uLaCET-GAP-DeepWrite") - sq_m("C4-uLaCET-GAP-Muon-Elastic"), 2)
                if ("C4-uLaCET-GAP-DeepWrite" in results and "C4-uLaCET-GAP-Muon-Elastic" in results)
                else None
            ),
            "passed_above_22pct_bag_threshold": pass_ceil,
            "passed_beats_nofast_by_5pts": pass_gap,
            "passed": pass_ceil and pass_gap,
            "summary": (
                f"PASS: {best_arm} achieves {best_sq:.2f}% single-query cross-chunk recall "
                f"(+{best_sq - bag_ceiling:.2f} pts above bag-of-values ceiling {bag_ceiling:.2f}%, "
                f"+{best_sq - nofast_sq:.2f} pts vs NoFastMem)."
                if (pass_ceil and pass_gap)
                else f"FAIL: Best uLaCET arm ({best_arm}) scored {best_sq:.2f}% single-query cross-chunk recall "
                f"(in_bag={best_in_bag:.1f}%, bag ceiling={bag_ceiling:.2f}%, NoFastMem={nofast_sq:.2f}%)."
            ),
        }
    else:
        verdict = {"test": "Test_C_uLaCET_ConfoundFree_SingleQuery_v3", "status": "partial_run", "completed_arms": list(results.keys())}

    summary = {
        "experiment": "Exp3_v3_KillTestC_uLaCET_LongContext",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
