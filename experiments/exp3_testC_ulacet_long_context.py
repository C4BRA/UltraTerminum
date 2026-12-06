"""Experiment 3 (Kill-Test C): uLaCET-MoE Chunk-Seam Recall & Elastic Long-Context Persistence.

Fair mechanistic isolation of Pillar 1 (`uLaCET-MoE`):
    - Sequences span 4 exact 128-token chunks (seq_len=512, fast_chunk_concepts=128).
    - ALL arms (including C4-NoFastMem!) use identical chunked Tier-1 attention
      (`chunk_core_always=True`) so global attention CANNOT leak across chunk boundaries.
    - 8 unique (key, value) bindings placed across 4 zones (far chunk 0, mid chunk 1,
      seam chunk 2, near chunk 3), ALL 8 queried at the end of chunk 3 (chance=3.125%).

Arms:
    1. C4-NoFastMem: Chunked Tier 1 + Tier 0 KDA only (no fast-weight pool)
    2. C4-uLaCET-FullTarget: uLaCET-MoE writing raw concept c_t (no GAP-TTT filtering)
    3. C4-uLaCET-GAP-Muon-Elastic: Full Pillar 1 (writing predictive gap e_t + Muon + Elastic Fisher)

Fits in <2 GB VRAM (T4/L4/A100 safe!):
    python experiments/exp3_testC_ulacet_long_context.py --preset reasoning --seq-len 512 --steps 1000 --batch-size 32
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
) -> Dict[str, float]:
    model.eval()
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    correct_z = [0, 0, 0, 0]
    total_z = [0, 0, 0, 0]
    state_mb = 0.0

    for _ in range(n_batches):
        x, y, ans_pos, zones = gen.next_batch(batch_size, device)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x, targets=y, return_diagnostics=True)
        else:
            out = model(x, targets=y, return_diagnostics=True)

        b_idx = torch.arange(x.size(0), device=device).unsqueeze(1).expand_as(ans_pos)
        preds = out.logits[b_idx, ans_pos].argmax(dim=-1)
        gold = y[b_idx, ans_pos]
        hits = preds == gold
        for z in range(4):
            zm = zones == z
            correct_z[z] += int((hits & zm).sum().item())
            total_z[z] += int(zm.sum().item())
        if "fast_state_mb_per_seq" in out.metrics:
            state_mb = out.metrics["fast_state_mb_per_seq"]

    res: Dict[str, float] = {}
    accs = []
    for z, name in enumerate(gen.ZONE_NAMES):
        acc = 100.0 * correct_z[z] / max(total_z[z], 1)
        res[f"acc_{name}"] = round(acc, 2)
        accs.append(acc)

    res["acc_mean"] = round(sum(accs) / 4.0, 2)
    res["acc_cross_chunk_mean"] = round((accs[0] + accs[1] + accs[2]) / 3.0, 2)
    res["seam_drop_pts"] = round(res["acc_near_chunk3"] - res["acc_seam_chunk2"], 2)
    res["fast_state_mb_per_seq"] = round(state_mb, 3)
    return res


def train_ruler_arm(
    name: str,
    model: Continuum4Model,
    train_gen: MultiChunkRulerGenerator,
    val_gen: MultiChunkRulerGenerator,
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
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    total_tokens = 0
    model.train()

    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup_steps=warmup)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        x, y, _, _ = train_gen.next_batch(batch_size, device)
        total_tokens += x.numel()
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
            ev = eval_seam_profile(model, val_gen, batch_size=batch_size, n_batches=6, device=device)
            print(
                f"[{name}] step {step+1}/{steps} | ce={out.ce_loss.item():.3f} | mean={ev['acc_mean']:.1f}% "
                f"(far={ev['acc_far_chunk0']:.0f}%, mid={ev['acc_mid_chunk1']:.0f}%, "
                f"seam={ev['acc_seam_chunk2']:.0f}%, near={ev['acc_near_chunk3']:.0f}%) "
                f"| state={ev['fast_state_mb_per_seq']:.2f}MB/seq"
            )
            model.train()

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    final_ev = eval_seam_profile(model, val_gen, batch_size=batch_size, n_batches=12, device=device)
    return {
        "params": count_parameters(model),
        "elapsed_sec": round(elapsed, 2),
        "tok_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "peak_vram_mb": round(peak_mb, 1),
        "eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3 (Kill-Test C): uLaCET-MoE Chunk-Seam Recall")
    parser.add_argument("--preset", choices=["tiny", "reasoning", "micro"], default="reasoning")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="runs/exp3_testC_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256
    chunk_len = args.seq_len // 4
    train_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed)
    val_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed + 500)

    def mk(**kw):
        fn = {"tiny": c4_tiny, "reasoning": c4_reasoning, "micro": c4_micro}[args.preset]
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            use_dynamic_chunking=False,   # Exact deterministic 4-chunk boundary alignment
            chunk_core_always=True,       # Fair isolation: NoFastMem uses the SAME local chunk window!
            fast_chunk_concepts=chunk_len,
            codec_swa_window=64,
            max_loops=1,                  # Isolate Pillar 1 fast-weight memory cleanly
            **kw,
        )

    arms = [
        ("C4-NoFastMem", mk(phase=2, use_ulacet_memory=False)),
        ("C4-uLaCET-FullTarget", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=False)),
        ("C4-uLaCET-GAP-Muon-Elastic", mk(phase=3, use_ulacet_memory=True, fast_write_surprise_only=True)),
    ]

    results = {}
    for name, cfg in arms:
        torch.manual_seed(args.seed)
        model = Continuum4Model(cfg)
        pc = count_parameters(model)
        print(f"\n--- Arm: {name} | active={pc['active_neural_params']/1e6:.2f}M | chunk={chunk_len} (chance=3.1%) ---")
        results[name] = train_ruler_arm(name, model, train_gen, val_gen, args.steps, args.batch_size, args.lr, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gap_cross = results["C4-uLaCET-GAP-Muon-Elastic"]["eval"]["acc_cross_chunk_mean"]
    full_cross = results["C4-uLaCET-FullTarget"]["eval"]["acc_cross_chunk_mean"]
    nofast_cross = results["C4-NoFastMem"]["eval"]["acc_cross_chunk_mean"]
    seam_drop = results["C4-uLaCET-GAP-Muon-Elastic"]["eval"]["seam_drop_pts"]

    verdict = {
        "test": "Test_C_uLaCET_Chunk_Seam_Recall",
        "chance_acc_pct": 3.125,
        "gap_vs_nofast_cross_chunk_pts": round(gap_cross - nofast_cross, 2),
        "full_vs_nofast_cross_chunk_pts": round(full_cross - nofast_cross, 2),
        "seam_drop_pts": seam_drop,
        "passed_ulacet_beats_nofast": max(gap_cross, full_cross) > nofast_cross + 1.0,
    }

    summary = {
        "experiment": "Exp3_KillTestC_uLaCET_LongContext",
        "device": str(device),
        "config": vars(args),
        "verdict": verdict,
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
