"""Experiment 4: Full Four-Pillar Viability Showdown (Progressive Awakening Phase 1 -> 2 -> 3).

Trains three iso-active-parameter models on real text with identical token budgets:
    1. Baseline-Transformer-MoE (Pillar 4 only)
    2. Baseline-KDA-MoE (2-pillar industrial hybrid: Qwen4 / Kimi-Linear family)
    3. Continuum-4-Full (Progressive Awakening Phase 1 -> Phase 2 -> Phase 3: ALL FOUR PILLARS!)

Tracks:
    - Real text validation perplexity (language modeling viability)
    - SIGReg effective rank ratio (collapse-free Pillar 3 viability)
    - MoE load CV & dead experts (Pillar 4 stability without aux-loss interference)
    - Per-loop world MSE monotonic gain (Pillar 2 non-dead-compute proof)
    - Constant per-sequence fast-weight HBM & throughput (Pillar 1 systems viability)

Typical Colab L4 / A100 Runtime:
    python experiments/exp4_four_pillar_showdown.py --dataset tinystories --steps 1200 --batch-size 16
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

from common import (
    cosine_lr,
    enable_fast_cuda_math,
    evaluate_lm,
    get_autocast_dtype,
    get_best_device,
    make_optimizer,
    save_result_summary,
    train_language_model,
)
from continuum4.config import baseline_micro, c4_micro, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters
from continuum4.model import BaselineMoEModel, Continuum4Model


def train_c4_progressive_awakening(
    model: Continuum4Model,
    train_batcher,
    val_batcher,
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
) -> Dict[str, object]:
    """Run the 3-phase Progressive Awakening curriculum (40% P1 -> 30% P2 -> 30% P3)."""
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    model = model.to(device)
    opt = make_optimizer(model, lr=lr)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    p1_end = int(total_steps * 0.40)
    p2_end = int(total_steps * 0.70)
    warmup = max(20, total_steps // 12)
    eval_every = max(total_steps // 6, 1)

    train_elapsed = 0.0
    t_seg = time.perf_counter()
    total_tokens = 0
    history = []

    model.train()
    for step in range(total_steps):
        is_log_step = ((step + 1) % eval_every == 0) or (step == total_steps - 1)
        # Progressive Awakening Phase transitions (zero architecture surgery — smooth weight reuse!)
        if step < p1_end:
            new_phase = 1
        elif step < p2_end:
            new_phase = 2
        else:
            new_phase = 3

        if model.cfg.phase != new_phase:
            model.cfg.phase = new_phase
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
                    out = model(x, targets=y, return_diagnostics=False, need_logits=False)
                    loss = out.loss / grad_accum
            else:
                out = model(x, targets=y, return_diagnostics=False, need_logits=False)
                loss = out.loss / grad_accum
            loss.backward()
            accum_ce.add_(out.ce_loss.detach().float() / grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        post_stats = model.post_optimizer_step(return_metrics=is_log_step)

        if is_log_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed += time.perf_counter() - t_seg
            val_m = evaluate_lm(model, val_batcher, batch_size=batch_size, n_batches=16, device=device)
            rec = {
                "step": step + 1,
                "phase": model.cfg.phase,
                "train_ce": round(float(accum_ce.item()), 4),
                "val_ce": round(val_m["val_ce"], 4),
                "val_ppl": round(val_m["val_ppl"], 3),
                "tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
                **{k: round(v, 4) for k, v in post_stats.items()},
                **{k: round(v, 4) for k, v in val_m.items() if k not in ("val_ce", "val_ppl")},
            }
            history.append(rec)
            print(
                f"[Continuum-4-Full | P{model.cfg.phase}] step {step+1}/{total_steps} | "
                f"val_ppl={rec['val_ppl']:.2f} | eff_rank={rec.get('effective_rank_ratio', 0):.3f} | "
                f"moe_cv={rec.get('moe_load_cv', 0):.3f} | state={rec.get('fast_state_mb_per_seq', 0):.2f}MB"
            )
            model.train()
            t_seg = time.perf_counter()

    elapsed = train_elapsed
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )
    return {
        "label": "Continuum-4-Full",
        "params": count_parameters(model),
        "steps": total_steps,
        "total_tokens": total_tokens,
        "elapsed_sec": round(elapsed, 2),
        "avg_tok_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mem_mb, 1),
        "final": history[-1] if history else {},
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Full 4-Pillar Viability Showdown")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="tinystories")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    parser.add_argument("--out", type=str, default="runs/exp4_showdown_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256 if args.dataset == "synthetic" else 50257
    train_b, val_b = make_text_batchers(
        dataset=args.dataset, seq_len=args.seq_len, vocab_size=vocab_size, seed=args.seed
    )

    if args.preset == "tiny":
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
        c4_cfg = c4_tiny(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1)
    else:
        tf_cfg = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        kda_cfg = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
        c4_cfg = c4_micro(vocab_size=vocab_size, max_seq_len=args.seq_len, phase=1)

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results = {}
    for name, cfg in [("Baseline-Transformer-MoE", tf_cfg), ("Baseline-KDA-MoE", kda_cfg)]:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        torch.manual_seed(args.seed)
        m = BaselineMoEModel(cfg)
        params = count_parameters(m)
        res = train_language_model(
            m, train_b, val_b, steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, eval_every=max(args.steps // 6, 1),
            device=device, label=name, compile_model=args.compile,
        )
        res["params"] = params
        results[name] = res
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "Continuum-4-Full" not in skip_set:
        torch.manual_seed(args.seed)
        c4_model = Continuum4Model(c4_cfg)
        results["Continuum-4-Full"] = train_c4_progressive_awakening(
            c4_model, train_b, val_b, total_steps=args.steps, batch_size=args.batch_size,
            grad_accum=args.grad_accum, lr=args.lr, device=device,
        )

    summary = {
        "experiment": "Exp4_Full_Four_Pillar_Showdown",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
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
