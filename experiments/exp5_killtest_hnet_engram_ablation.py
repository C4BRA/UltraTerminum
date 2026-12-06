"""Experiment 5 (Kill-Test E): H-Net Dynamic Chunking vs. Fixed Stride vs. None & Engram Attribution.

Clean 2x factorized Tier-0 attribution holding Tier-0 KDA/SWA + Tier-1 Core strictly constant
(`phase=1`, `use_sigreg=False`, `use_world_model=False`, `use_ulacet_memory=False`):
    1. C4-NoChunk-NoEngram:        chunking=none,         engram=OFF  (pure KDA/SWA + Core)
    2. C4-NoChunk-PlusEngram:      chunking=none,         engram=ON   (isolates Engram O(1) gain)
    3. C4-FixedStride4-PlusEngram: chunking=fixed_stride, engram=ON   (zero-sync causal stride baseline)
    4. C4-HNet4-PlusEngram:        chunking=hnet,         engram=ON   (isolates learned H-Net routing)

Supports BOTH GPT-2 BPE (default) AND raw UTF-8 `--byte-mode` (`vocab_size=256`, reports
bits-per-byte `val_bpb = val_ce / ln(2)`) so we can test whether H-Net pays off on top of
BPE tokens vs. raw byte streams where published literature shows its strongest gains.

Kill Criteria:
    - Keep Engram if `NoChunk+Engram` improves val_ppl over `NoChunk-NoEngram` by >= 1.0% (delta <= -1.0%).
    - Keep H-Net (over deterministic zero-sync FixedStride) if `HNet4` improves val_ppl over
      `FixedStride4` by >= 1.0% (delta <= -1.0%).

Usage on Colab L4:
    python experiments/exp5_killtest_hnet_engram_ablation.py --dataset tinystories --steps 600
    python experiments/exp5_killtest_hnet_engram_ablation.py --dataset fineweb_edu --byte-mode --steps 600
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from common import (
    get_best_device,
    reset_batcher_rng,
    save_result_summary,
    train_language_model,
)
from continuum4.config import c4_micro, c4_tiny
from continuum4.data import make_text_batchers
from continuum4.diagnostics import count_parameters
from continuum4.model import Continuum4Model


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5 (Kill-Test E): H-Net & Engram Attribution")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--dataset", choices=["synthetic", "tinystories", "fineweb_edu"], default="tinystories")
    parser.add_argument("--byte-mode", action="store_true", help="Raw UTF-8 byte stream (vocab=256, reports BPB)")
    parser.add_argument("--target-ratio", type=float, default=4.0, help="Target compression stride/ratio")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--train-tokens", type=int, default=25_000_000, help="Min cached train tokens (auto-raised for single-pass)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on CUDA")
    parser.add_argument("--out", type=str, default="runs/exp5_hnet_engram_summary.json")
    args = parser.parse_args()

    device = get_best_device()
    vocab_size = 256 if (args.dataset == "synthetic" or args.byte_mode) else 50257
    tokens_per_arm = args.steps * args.batch_size * args.grad_accum * args.seq_len
    cached_req = max(args.train_tokens, tokens_per_arm)
    ratio_int = max(int(round(args.target_ratio)), 1)

    print(
        f"Running Experiment 5 (Kill-Test E: H-Net & Engram) on device={device} | preset={args.preset} "
        f"| dataset={args.dataset} | byte_mode={args.byte_mode} | vocab={vocab_size} "
        f"| tokens/arm={tokens_per_arm/1e6:.2f}M"
    )
    train_b, val_b = make_text_batchers(
        dataset=args.dataset,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        train_tokens=cached_req,
        seed=args.seed,
        byte_mode=args.byte_mode,
    )
    actual_cached = len(train_b.data) if hasattr(train_b, "data") else tokens_per_arm
    data_hygiene = {
        "tokens_per_arm": tokens_per_arm,
        "cached_train_tokens": int(actual_cached),
        "effective_epochs": round(tokens_per_arm / max(actual_cached, 1), 3),
        "single_pass": tokens_per_arm <= actual_cached,
        "tokenization": "utf8_bytes" if args.byte_mode else ("synthetic" if args.dataset == "synthetic" else "gpt2_bpe"),
    }

    fn = c4_tiny if args.preset == "tiny" else c4_micro

    def mk(**kw):
        return fn(
            vocab_size=vocab_size,
            max_seq_len=args.seq_len,
            pad_token_id=0 if vocab_size == 256 else 50256,
            phase=1,
            use_sigreg=False,
            use_world_model=False,
            use_ulacet_memory=False,
            target_compression_ratio=args.target_ratio,
            **kw,
        )

    fixed_name = f"C4-FixedStride{ratio_int}-PlusEngram"
    hnet_name = f"C4-HNet{ratio_int}-PlusEngram"
    arm_specs: List[Tuple[str, Any]] = [
        ("C4-NoChunk-NoEngram", lambda: Continuum4Model(mk(use_dynamic_chunking=False, chunking_mode="none", use_engram=False))),
        ("C4-NoChunk-PlusEngram", lambda: Continuum4Model(mk(use_dynamic_chunking=False, chunking_mode="none", use_engram=True))),
        (fixed_name, lambda: Continuum4Model(mk(use_dynamic_chunking=True, chunking_mode="fixed_stride", use_engram=True))),
        (hnet_name, lambda: Continuum4Model(mk(use_dynamic_chunking=True, chunking_mode="hnet", use_engram=True))),
    ]

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    results: Dict[str, Any] = {}
    ln2 = math.log(2.0)

    for name, factory in arm_specs:
        if name in skip_set:
            print(f"\n--- Skipping arm: {name} ---")
            continue
        torch.manual_seed(args.seed)
        reset_batcher_rng(train_b, args.seed)
        reset_batcher_rng(val_b, args.seed + 777)

        model = factory()
        params = count_parameters(model)
        print(
            f"\n--- Arm: {name} | total={params['total_params']/1e6:.2f}M "
            f"| neural_hbm={params['neural_hbm_params']/1e6:.2f}M "
            f"| engram={params['engram_table_params']/1e6:.2f}M "
            f"| active={params['active_neural_params']/1e6:.2f}M ---"
        )
        res = train_language_model(
            model=model,
            train_batcher=train_b,
            val_batcher=val_b,
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            device=device,
            label=name,
            compile_model=args.compile,
        )
        if args.byte_mode and "val_ce" in res["final"]:
            res["final"]["val_bpb"] = round(res["final"]["val_ce"] / ln2, 4)
            print(f"[{name}] Final BPB = {res['final']['val_bpb']:.4f} bits/byte")
        res["params"] = params
        results[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verdict: Dict[str, Any] = {
        "test": "Test_E_HNet_and_Engram_Attribution",
        "byte_mode": args.byte_mode,
        "target_ratio": args.target_ratio,
    }
    if "C4-NoChunk-NoEngram" in results and "C4-NoChunk-PlusEngram" in results:
        p0 = results["C4-NoChunk-NoEngram"]["final"]["val_ppl"]
        p1 = results["C4-NoChunk-PlusEngram"]["final"]["val_ppl"]
        eng_pct = round(100.0 * (p1 - p0) / max(p0, 1e-6), 3)
        verdict["engram_delta_ppl_pct"] = eng_pct
        verdict["keep_engram"] = eng_pct <= -1.0
        if args.byte_mode:
            verdict["engram_delta_bpb"] = round(
                results["C4-NoChunk-PlusEngram"]["final"]["val_bpb"] - results["C4-NoChunk-NoEngram"]["final"]["val_bpb"], 4
            )

    if fixed_name in results and hnet_name in results:
        pf = results[fixed_name]["final"]["val_ppl"]
        ph = results[hnet_name]["final"]["val_ppl"]
        hf_pct = round(100.0 * (ph - pf) / max(pf, 1e-6), 3)
        verdict["hnet_vs_fixed_delta_ppl_pct"] = hf_pct
        verdict["hnet_speedup_vs_fixed"] = round(
            results[hnet_name]["avg_tok_per_sec"] / max(results[fixed_name]["avg_tok_per_sec"], 1e-6), 3
        )
        verdict["keep_hnet_over_fixed"] = hf_pct <= -1.0
        if args.byte_mode:
            verdict["hnet_vs_fixed_delta_bpb"] = round(
                results[hnet_name]["final"]["val_bpb"] - results[fixed_name]["final"]["val_bpb"], 4
            )

    if "C4-NoChunk-PlusEngram" in results and hnet_name in results:
        pn = results["C4-NoChunk-PlusEngram"]["final"]["val_ppl"]
        ph = results[hnet_name]["final"]["val_ppl"]
        verdict["hnet_vs_nochunk_delta_ppl_pct"] = round(100.0 * (ph - pn) / max(pn, 1e-6), 3)
        verdict["hnet_speedup_vs_nochunk"] = round(
            results[hnet_name]["avg_tok_per_sec"] / max(results["C4-NoChunk-PlusEngram"]["avg_tok_per_sec"], 1e-6), 3
        )

    if "C4-NoChunk-PlusEngram" in results and fixed_name in results:
        pn = results["C4-NoChunk-PlusEngram"]["final"]["val_ppl"]
        pf = results[fixed_name]["final"]["val_ppl"]
        verdict["fixed_vs_nochunk_delta_ppl_pct"] = round(100.0 * (pf - pn) / max(pn, 1e-6), 3)
        verdict["fixed_speedup_vs_nochunk"] = round(
            results[fixed_name]["avg_tok_per_sec"] / max(results["C4-NoChunk-PlusEngram"]["avg_tok_per_sec"], 1e-6), 3
        )

    recs = []
    if "keep_engram" in verdict:
        recs.append("KEEP Engram" if verdict["keep_engram"] else "DROP/RE-EVALUATE Engram (<1% PPL gain)")
    if "keep_hnet_over_fixed" in verdict:
        recs.append(
            "KEEP H-Net router"
            if verdict["keep_hnet_over_fixed"]
            else f"REPLACE H-Net with {fixed_name} or NoChunk (H-Net <1% PPL better than fixed stride)"
        )
    verdict["recommendation"] = " | ".join(recs) if recs else "partial_run"

    summary = {
        "experiment": "Exp5_KillTestE_HNet_and_Engram_Attribution",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "config": vars(args),
        "data_hygiene": data_hygiene,
        "verdict": verdict,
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
