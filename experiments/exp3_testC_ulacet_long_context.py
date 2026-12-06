"""Experiment 3 (Kill-Test C): uLaCET-MoE Chunk-Seam Recall & Elastic Long-Context Persistence.

Tests Pillar 1 (Globally Shared uLaCET-MoE with Muon Large-Chunk Updates + Fisher Elastic
Anchor + GAP-TTT) across multi-chunk RULER associative recall:
    1. C4-NoFastMem: Phase 2 control (no uLaCET-MoE; relies only on local SWA/KDA)
    2. C4-uLaCET-FullTarget: uLaCET-MoE writing raw concept c_t (no GAP-TTT filtering)
    3. C4-uLaCET-GAP-Muon-Elastic: Full Continuum-4 Pillar 1 (writing predictive gap e_t
       + Muon orthogonalization + Fisher elastic anchor)

Measures accuracy stratified by needle distance relative to the chunk boundary:
    - intra_chunk (near end)
    - cross_1_seam (right across 1st chunk boundary -> Kill-Test C seam cliff detector!)
    - far_chunks (3+ chunks back -> tests Elastic Fisher persistence against forgetting!)
Plus logs constant fast-weight HBM per sequence and tokens/sec throughput.

Typical Colab L4 Runtime (~0.6 - 1.0 Compute Units):
    python experiments/exp3_testC_ulacet_long_context.py --seq-len 1024 --steps 800 --batch-size 16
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
    """Evaluate RULER accuracy across needle positions spanning far -> seam -> intra-chunk."""
    model.eval()
    amp_dtype = get_autocast_dtype(device)
    buckets = {
        "far_start_10pct": 0.10,
        "mid_35pct": 0.35,
        "seam_60pct": 0.60,
        "near_85pct": 0.85,
    }
    res: Dict[str, float] = {}
    accs = []
    state_mb = 0.0

    for label, frac in buckets.items():
        correct = 0
        total = 0
        for _ in range(n_batches):
            x, y, ans_pos, _ = gen.next_batch(batch_size, device, needle_position_frac=frac)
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
            if "fast_state_mb_per_seq" in out.metrics:
                state_mb = out.metrics["fast_state_mb_per_seq"]
        acc = 100.0 * correct / max(total, 1)
        res[f"acc_{label}"] = round(acc, 2)
        accs.append(acc)

    res["acc_mean"] = round(sum(accs) / max(len(accs), 1), 2)
    res["seam_drop_pts"] = round(res["acc_near_85pct"] - res["acc_seam_60pct"], 2)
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
    amp_dtype = get_autocast_dtype(device)
    model = model.to(device)
    opt = make_optimizer(model, lr=lr, weight_decay=0.05)
    warmup = max(30, steps // 10)
    t0 = time.perf_counter()
    total_tokens = 0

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

        if (step + 1) % max(steps // 4, 1) == 0 or step == steps - 1:
            ev = eval_seam_profile(model, val_gen, batch_size=batch_size, n_batches=4, device=device)
            print(
                f"[{name}] step {step+1}/{steps} | mean={ev['acc_mean']:.1f}% "
                f"(far={ev['acc_far_start_10pct']:.0f}%, seam={ev['acc_seam_60pct']:.0f}%, "
                f"near={ev['acc_near_85pct']:.0f}%) | state={ev['fast_state_mb_per_seq']:.2f}MB/seq"
            )
            model.train()

    elapsed = time.perf_counter() - t0
    final_ev = eval_seam_profile(model, val_gen, batch_size=batch_size, n_batches=8, device=device)
    return {
        "params": count_parameters(model),
        "elapsed_sec": round(elapsed, 2),
        "tok_per_sec": round(total_tokens / max(elapsed, 1e-6), 1),
        "eval": final_ev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3 (Kill-Test C): uLaCET-MoE Long-Context Chunk Seam")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--chunk-concepts", type=int, default=64)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="runs/exp3_testC_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 512
    train_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed)
    val_gen = MultiChunkRulerGenerator(vocab_size=vocab_size, seq_len=args.seq_len, seed=args.seed + 500)

    # Restrict local SWA window tightly (< chunk size) so cross-chunk recall MUST use KDA + uLaCET-MoE!
    def mk(**kw):
        fn = c4_tiny if args.preset == "tiny" else c4_micro
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            codec_swa_window=64,
            engram_table_size=2048,
            fast_chunk_concepts=args.chunk_concepts,
            max_loops=2,  # Light depth so we isolate Pillar 1 fast-weight memory cleanly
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
        print(f"\n--- Arm: {name} ---")
        results[name] = train_ruler_arm(name, model, train_gen, val_gen, args.steps, args.batch_size, args.lr, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gap_far = results["C4-uLaCET-GAP-Muon-Elastic"]["eval"]["acc_far_start_10pct"]
    nofast_far = results["C4-NoFastMem"]["eval"]["acc_far_start_10pct"]
    seam_drop = results["C4-uLaCET-GAP-Muon-Elastic"]["eval"]["seam_drop_pts"]

    verdict = {
        "test": "Test_C_uLaCET_Chunk_Seam_Recall",
        "far_recall_gain_over_nofast_pts": round(gap_far - nofast_far, 2),
        "seam_drop_pts": seam_drop,
        "passed_no_severe_seam_cliff": seam_drop <= 15.0 and gap_far >= nofast_far,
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
