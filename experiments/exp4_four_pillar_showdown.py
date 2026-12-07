"""Experiment 4 v4: Final Integration Showdown (Pruned C4v4 vs. Transformer-MoE & KDA-MoE).

Supports both legacy v3 flags and the pruned v4 defaults (`--use-v4-defaults` -> drops H-Net &
layer-0 Engram, uses calibrated `SIGReg w=0.03`, raw `FullTarget` fast-weight writes, strictly
non-overlapping single-pass 25M token buffer, and `10/10` `grouped_mm` on both baselines).

Usage on Colab L4:
    python experiments/exp4_four_pillar_showdown.py --dataset fineweb_edu --use-v4-defaults --steps 1200 --batch-size 32 --grad-accum 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import (
    cosine_lr,
    enable_fast_cuda_math,
    evaluate_lm,
    get_autocast_dtype,
    get_best_device,
    make_optimizer,
    reset_batcher_rng,
    save_result_summary,
    train_language_model,
)
from continuum4.config import baseline_micro, c4_micro, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters
from continuum4.model import BaselineMoEModel, Continuum4Model
from continuum4.routing import AuxLossFreeMoE


@torch.no_grad()
def _collect_loop_diagnostics(
    model: Continuum4Model,
    val_batcher: Any,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    amp_dtype = get_autocast_dtype(device)
    sums: Dict[str, float] = {}
    n_b = 2
    for _ in range(n_b):
        x, y = val_batcher.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=True, need_logits=False)
        else:
            out = model(x, targets=y, return_diagnostics=True, need_logits=False)
        for k, v in out.metrics.items():
            if k.startswith("loop") and isinstance(v, (int, float)):
                sums[k] = sums.get(k, 0.0) + float(v)
    return {k: round(v / n_b, 5) for k, v in sums.items()}


def train_c4_progressive_awakening(
    model: Continuum4Model,
    train_batcher: Any,
    val_batcher: Any,
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    eval_batches: int,
    max_phase: int,
    device: torch.device,
    compile_model: bool = False,
) -> Dict[str, Any]:
    """Run Progressive Awakening up to `max_phase` (1, 2, or 3)."""
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    raw_model = model.to(device)
    run_model: torch.nn.Module = raw_model
    if compile_model and device.type == "cuda":
        try:
            run_model = torch.compile(raw_model, dynamic=True)
        except Exception as exc:
            print(f"[Continuum-4-Full] torch.compile unavailable ({exc}); running eager.")
            run_model = raw_model
    opt = make_optimizer(raw_model, lr=lr)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    p1_end = int(total_steps * 0.40) if max_phase >= 2 else total_steps
    p2_end = int(total_steps * 0.70) if max_phase >= 3 else total_steps
    warmup = max(20, total_steps // 12)
    eval_every = max(total_steps // 6, 1)

    train_elapsed = 0.0
    t_seg = time.perf_counter()
    total_tokens = 0
    history = []

    raw_model.train()
    for step in range(total_steps):
        is_log_step = ((step + 1) % eval_every == 0) or (step == total_steps - 1)
        if step < p1_end:
            new_phase = 1
        elif step < p2_end:
            new_phase = 2
        else:
            new_phase = 3

        if raw_model.cfg.phase != new_phase:
            raw_model.cfg.phase = new_phase
            print(f"\n>>> [Continuum-4-Full] AWAKENING PHASE {new_phase} at step {step+1}/{total_steps} <<<")

        cur_lr = cosine_lr(step, total_steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        accum_ce = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(grad_accum):
            x, y = train_batcher.next_batch(batch_size, device)
            total_tokens += x.numel()
            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)
                    loss = out.loss / grad_accum
            else:
                out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)
                loss = out.loss / grad_accum
            loss.backward()
            accum_ce.add_(out.ce_loss.detach().float() / grad_accum)

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        post_stats = raw_model.post_optimizer_step(return_metrics=is_log_step)

        if is_log_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed += time.perf_counter() - t_seg
            val_m = evaluate_lm(raw_model, val_batcher, batch_size=batch_size, n_batches=eval_batches, device=device)
            loop_diag = _collect_loop_diagnostics(raw_model, val_batcher, batch_size=batch_size, device=device) if step == total_steps - 1 else {}
            rec = {
                "step": step + 1,
                "tokens_seen": total_tokens,
                "elapsed_sec": round(train_elapsed, 2),
                "phase": raw_model.cfg.phase,
                "train_ce": round(float(accum_ce.item()), 4),
                "val_ce": round(val_m["val_ce"], 4),
                "val_ppl": round(val_m["val_ppl"], 3),
                "tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
                **{k: round(v, 4) for k, v in post_stats.items()},
                **{k: round(v, 4) for k, v in val_m.items() if k not in ("val_ce", "val_ppl")},
                **loop_diag,
            }
            history.append(rec)
            print(
                f"[Continuum-4-Full | P{raw_model.cfg.phase}] step {step+1}/{total_steps} ({train_elapsed:.0f}s) | "
                f"val_ppl={rec['val_ppl']:.2f} | tok/s={rec['tok_per_sec']:.0f} | "
                f"eff_rank={rec.get('effective_rank_ratio', 0):.3f} | "
                f"r2={rec.get('world_r2_h1', 0):.3f} | "
                f"moe_cv={rec.get('moe_load_cv', 0):.3f} | state={rec.get('fast_state_mb_per_seq', 0):.2f}MB"
            )
            raw_model.train()
            t_seg = time.perf_counter()

    moes = [m for m in raw_model.modules() if isinstance(m, AuxLossFreeMoE)]
    g_ok = sum(1 for m in moes if m._grouped_mm_ok is True)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )
    return {
        "label": "Continuum-4-Full",
        "params": count_parameters(raw_model),
        "grouped_mm_layers": f"{g_ok}/{len(moes)}",
        "steps": total_steps,
        "total_tokens": total_tokens,
        "elapsed_sec": round(train_elapsed, 2),
        "avg_tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mem_mb, 1),
        "final": history[-1] if history else {},
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4 v4: Final Integration Showdown")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="fineweb_edu")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=25_000_000)
    parser.add_argument("--use-v4-defaults", action="store_true", help="Apply Exp-5/Exp-3 pruned defaults (NoEngram, NoChunk, FullTarget, SIGReg=0.03)")
    parser.add_argument("--no-engram", action="store_true")
    parser.add_argument("--no-mhc", action="store_true")
    parser.add_argument("--max-phase", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--max-loops", type=int, default=4)
    parser.add_argument("--fast-chunk-concepts", type=int, default=128)
    parser.add_argument("--full-target-write", action="store_true", help="Write raw c_t instead of GAP residual e_t")
    parser.add_argument("--sigreg-weight", type=float, default=0.03)
    parser.add_argument("--world-weight", type=float, default=0.15)
    parser.add_argument("--lane-split", action="store_true")
    parser.add_argument("--deep-write", action="store_true")
    parser.add_argument("--chunking-mode", choices=["hnet", "fixed_stride", "none"], default="hnet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=str, default="runs/exp4_v4_showdown_summary.json")
    args = parser.parse_args()

    if args.use_v4_defaults:
        args.no_engram = True
        args.chunking_mode = "none"
        args.full_target_write = True

    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm + args.seq_len + 1)

    print(
        f"Running Experiment 4 v4 on device={device} | dataset={args.dataset} | "
        f"engram={not args.no_engram} | chunk={args.chunking_mode} | max_phase={args.max_phase} | "
        f"full_target={args.full_target_write} | tokens/arm={tokens_per_arm/1e6:.2f}M"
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

    c4_kw = dict(
        vocab_size=vocab_size,
        max_seq_len=args.seq_len,
        phase=1,
        use_engram=not args.no_engram,
        use_mhc=not args.no_mhc,
        max_loops=args.max_loops,
        use_ulacet_memory=(args.max_phase >= 3),
        fast_chunk_concepts=args.fast_chunk_concepts,
        fast_write_surprise_only=not args.full_target_write,
        use_sigreg=(args.sigreg_weight > 0.0),
        use_world_model=(args.world_weight > 0.0),
        sigreg_loss_weight=args.sigreg_weight,
        world_loss_weight=args.world_weight,
        sigreg_on_world_lane=args.lane_split,
        fast_deep_write=args.deep_write,
        use_dynamic_chunking=(args.chunking_mode != "none"),
        chunking_mode=args.chunking_mode,
    )
    if args.preset == "tiny":
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        c4_cfg = c4_tiny(**c4_kw)
    else:
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        c4_cfg = c4_micro(**c4_kw)

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    for name, cfg in [("Baseline-Transformer-MoE", tf_cfg), ("Baseline-KDA-MoE", kda_cfg)]:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        torch.manual_seed(args.seed)
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)
        m = BaselineMoEModel(cfg)
        params = count_parameters(m)
        res = train_language_model(
            m, train_b, val_b, steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, eval_every=max(args.steps // 6, 1),
            eval_batches=args.eval_batches, device=device, label=name, compile_model=args.compile,
        )
        moes = [mod for mod in m.modules() if isinstance(mod, AuxLossFreeMoE)]
        res["grouped_mm_layers"] = f"{sum(1 for mod in moes if mod._grouped_mm_ok is True)}/{len(moes)}"
        res["params"] = params
        results[name] = res
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "Continuum-4-Full" not in skip_set:
        torch.manual_seed(args.seed)
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)
        c4_model = Continuum4Model(c4_cfg)
        results["Continuum-4-Full"] = train_c4_progressive_awakening(
            c4_model, train_b, val_b, total_steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, eval_batches=args.eval_batches,
            max_phase=args.max_phase, device=device, compile_model=args.compile,
        )
        del c4_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verdict: Dict[str, Any] = {"test": "Exp4_v4_Integration_Showdown"}
    if "Continuum-4-Full" in results:
        c4_f = results["Continuum-4-Full"]["final"]
        c4_ppl = c4_f["val_ppl"]
        c4_tps = results["Continuum-4-Full"]["avg_tok_per_sec"]
        c4_vram = results["Continuum-4-Full"]["peak_vram_mb"]
        verdict["c4_val_ppl"] = c4_ppl
        verdict["c4_eff_rank_ratio"] = c4_f.get("effective_rank_ratio")
        verdict["c4_world_r2_h1"] = c4_f.get("world_r2_h1")
        verdict["c4_moe_load_cv"] = c4_f.get("moe_load_cv")
        verdict["c4_loop_monotonic_gain"] = c4_f.get("loop_monotonic_gain")
        for bname, short in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bname in results:
                bppl = results[bname]["final"]["val_ppl"]
                btps = results[bname]["avg_tok_per_sec"]
                bvram = results[bname]["peak_vram_mb"]
                verdict[f"ppl_delta_vs_{short}_pct"] = round(100.0 * (c4_ppl - bppl) / max(bppl, 1e-6), 2)
                verdict[f"speed_delta_vs_{short}_pct"] = round(100.0 * (c4_tps - btps) / max(btps, 1e-6), 2)
                verdict[f"vram_delta_vs_{short}_pct"] = round(100.0 * (c4_vram - bvram) / max(bvram, 1e-6), 2) if bvram > 0 else 0.0
        rank_ok = (not (args.sigreg_weight > 0.0)) or ((c4_f.get("effective_rank_ratio") or 0.0) >= 0.40)
        if "ppl_delta_vs_kda_pct" in verdict:
            verdict["passed_vs_kda_3pct"] = rank_ok and (verdict["ppl_delta_vs_kda_pct"] <= 3.0)
        if "ppl_delta_vs_tf_pct" in verdict:
            verdict["passed_vs_tf_3pct"] = rank_ok and (verdict["ppl_delta_vs_tf_pct"] <= 3.0)
    else:
        verdict["status"] = "partial_run"

    keep_h = ("step", "phase", "tokens_seen", "elapsed_sec", "train_ce", "val_ce", "val_ppl", "tok_per_sec", "moe_load_cv", "effective_rank_ratio", "world_r2_h1")
    summary = {
        "experiment": "Exp4_v4_Integration_Showdown",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
        "arms": {
            k: {
                "params": v["params"],
                "grouped_mm_layers": v.get("grouped_mm_layers"),
                "final": v["final"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_tok_per_sec": v["avg_tok_per_sec"],
                "peak_vram_mb": v["peak_vram_mb"],
                "history": [{hk: r[hk] for hk in keep_h if hk in r} for r in v["history"]],
            }
            for k, v in results.items()
        },
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
