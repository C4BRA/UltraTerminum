"""Shared training, evaluation, hardware detection, and JSON summary utilities for Colab & local runs."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn


def get_best_device() -> torch.device:
    forced = os.environ.get("C4_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def enable_fast_cuda_math(device: torch.device) -> None:
    """Enable TF32 Tensor Cores on Ampere/Ada/Hopper GPUs (free ~2x on FP32 ops like KDA/SIGReg)."""
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def make_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.1) -> torch.optim.AdamW:
    decay, no_decay = [], []
    seen = set()
    is_cuda = False
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.is_cuda:
            is_cuda = True
        if p.ndim < 2 or "norm" in name or "emb" in name or "tables" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    kwargs: Dict[str, Any] = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if is_cuda:
        kwargs["fused"] = True
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        **kwargs,
    )


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 100, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


def train_language_model(
    model: nn.Module,
    train_batcher,
    val_batcher,
    steps: int,
    batch_size: int,
    lr: float = 4e-4,
    grad_accum: int = 1,
    eval_every: int = 100,
    eval_batches: int = 16,
    device: Optional[torch.device] = None,
    label: str = "model",
    compile_model: bool = False,
) -> Dict[str, Any]:
    """Train a language model with BF16 autocast, TF32, fused AdamW, chunked CE, and zero-sync loop."""
    device = device or get_best_device()
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    raw_model = model.to(device)
    run_model: nn.Module = raw_model
    if compile_model and device.type == "cuda":
        try:
            run_model = torch.compile(raw_model, dynamic=True)
        except Exception as exc:
            print(f"[{label}] torch.compile unavailable ({exc}); running eager.")
            run_model = raw_model
    optimizer = make_optimizer(raw_model, lr=lr)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup = max(20, steps // 10)
    history = []
    train_elapsed = 0.0
    total_tokens = 0
    t_seg = time.perf_counter()

    raw_model.train()
    for step in range(steps):
        is_log_step = ((step + 1) % eval_every == 0) or (step == steps - 1)
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_ce = torch.zeros((), device=device, dtype=torch.float32)
        last_out = None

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
            last_out = out

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        post_stats = (
            raw_model.post_optimizer_step(return_metrics=is_log_step)
            if hasattr(raw_model, "post_optimizer_step")
            else {}
        )

        if is_log_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_elapsed += time.perf_counter() - t_seg

            val_metrics = evaluate_lm(
                raw_model, val_batcher, batch_size=batch_size, n_batches=eval_batches, device=device
            )
            rec = {
                "step": step + 1,
                "tokens_seen": total_tokens,
                "elapsed_sec": round(train_elapsed, 2),
                "train_ce": round(float(accum_ce.item()), 4),
                "val_ce": round(val_metrics["val_ce"], 4),
                "val_ppl": round(val_metrics["val_ppl"], 3),
                "tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
                **{k: round(v, 4) for k, v in post_stats.items()},
                **{
                    k: round(v, 4)
                    for k, v in val_metrics.items()
                    if k not in ("val_ce", "val_ppl")
                },
            }
            if last_out is not None and last_out.sigreg_loss is not None:
                rec["sigreg_loss"] = round(float(last_out.sigreg_loss.item()), 5)
            if last_out is not None and last_out.world_loss is not None:
                rec["world_loss"] = round(float(last_out.world_loss.item()), 5)
            history.append(rec)
            print(
                f"[{label}] step {step+1}/{steps} ({train_elapsed:.0f}s) | train_ce={rec['train_ce']:.3f} "
                f"val_ce={rec['val_ce']:.3f} val_ppl={rec['val_ppl']:.2f} "
                f"tok/s={rec['tok_per_sec']:.0f}"
                + (f" eff_rank={rec.get('effective_rank_ratio', 0):.3f}" if "effective_rank_ratio" in rec else "")
                + (f" r2={rec.get('world_r2_h1', 0):.3f}" if "world_r2_h1" in rec else "")
                + (f" cv={rec.get('moe_load_cv', 0):.3f}" if "moe_load_cv" in rec else "")
            )
            raw_model.train()
            t_seg = time.perf_counter()

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )
    final_val = history[-1] if history else {}
    return {
        "label": label,
        "steps": steps,
        "total_tokens": total_tokens,
        "elapsed_sec": round(train_elapsed, 2),
        "avg_tok_per_sec": round(total_tokens / max(train_elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mem_mb, 1),
        "final": final_val,
        "history": history,
    }


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    val_batcher,
    batch_size: int,
    n_batches: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    from continuum4.sigreg import compute_collapse_diagnostics

    device = device or get_best_device()
    amp_dtype = get_autocast_dtype(device)
    model.eval()

    total_ce = 0.0
    extra_sums: Dict[str, float] = {}
    extra_counts: Dict[str, int] = {}
    pooled_concepts = []
    pooled_aux_concepts = []

    for i in range(n_batches):
        x, y = val_batcher.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                # Collect concepts WITHOUT running 16 wasted eigvalsh decompositions!
                out = model(x, targets=y, return_diagnostics=False, return_concepts_only=True, need_logits=False)
        else:
            out = model(x, targets=y, return_diagnostics=False, return_concepts_only=True, need_logits=False)

        total_ce += float(out.ce_loss.item())
        if out.concepts_for_diag is not None and len(pooled_concepts) < 16:
            pooled_concepts.append(out.concepts_for_diag)
        if getattr(out, "aux_concepts_for_diag", None) is not None and len(pooled_aux_concepts) < 16:
            pooled_aux_concepts.append(out.aux_concepts_for_diag)
        for k, v in out.metrics.items():
            if isinstance(v, (int, float)) and k not in (
                "effective_rank",
                "effective_rank_ratio",
                "mean_var",
                "mean_norm_ratio",
                "off_diag_cov_rms",
            ):
                extra_sums[k] = extra_sums.get(k, 0.0) + float(v)
                extra_counts[k] = extra_counts.get(k, 0) + 1

    mean_ce = total_ce / max(n_batches, 1)
    res = {
        "val_ce": mean_ce,
        "val_ppl": math.exp(min(mean_ce, 20.0)),
    }
    for k, s in extra_sums.items():
        res[k] = s / max(extra_counts[k], 1)

    # Compute covariance / effective-rank diagnostics over the full pooled eval concepts (N >> D!)
    if pooled_concepts:
        all_c = torch.cat(pooled_concepts, dim=0)
        res.update(compute_collapse_diagnostics(all_c))
    if pooled_aux_concepts:
        aux_diag = compute_collapse_diagnostics(torch.cat(pooled_aux_concepts, dim=0))
        res["concepts_eff_rank_ratio"] = aux_diag["effective_rank_ratio"]
        res["concepts_off_diag_cov_rms"] = aux_diag["off_diag_cov_rms"]
    return res


def reset_batcher_rng(batcher: Any, seed: int) -> None:
    """Reset a batcher's numpy RNG (and disjoint window permutation if supported)."""
    import numpy as np

    if hasattr(batcher, "reset_rng"):
        batcher.reset_rng(seed)
    elif hasattr(batcher, "rng"):
        batcher.rng = np.random.default_rng(seed)


def compute_mean_std(values: list[float]) -> Dict[str, float]:
    """Return sample mean & std (ddof=1 for n>1, 0.0 for n<=1) rounded cleanly."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mean = sum(values) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {"mean": round(mean, 3), "std": round(std, 3), "n": n}


def save_result_summary(summary: Dict[str, Any], out_path: str) -> None:
    """Save JSON result summary locally and mirror to Google Drive if mounted in Colab."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    p.write_text(text)

    drive_root = Path("/content/drive/MyDrive/UltraTerminum_Results")
    if Path("/content/drive/MyDrive").exists():
        drive_root.mkdir(parents=True, exist_ok=True)
        (drive_root / p.name).write_text(text)

    print("\n" + "=" * 72)
    print("COPY-PASTE THIS RESULT_SUMMARY.json BACK TO GEMINI:")
    print("=" * 72)
    print(text)
    print("=" * 72 + "\n")
