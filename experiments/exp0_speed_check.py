"""Experiment 0 v4: Fast GPU Throughput, VRAM & 10/10 `F.grouped_mm` Audit (~30s on Colab L4).

Verifies after the v4 audit fixes:
    1. Both `Baseline-Transformer-MoE` and `Baseline-KDA-MoE` activate `10/10` `F.grouped_mm`
       (fixing the Round-3 `0/10` FP32-residual autocast bug!).
    2. Pruned `C4v4-NoChunk-NoEngram` benefits from FlashAttention-2 `is_causal=True` and
       capped Epps-Pulley `SIGReg` at production `B=32, T=512`.
    3. Measures exact wall-clock cost of `K=1` vs `K=2` vs `K=4` loops and Phase 3 `uLaCET`.

Usage on Colab L4:
    python experiments/exp0_speed_check.py --preset micro --batch-size 32 --seq-len 512
    python experiments/exp0_speed_check.py --preset micro --compare-compile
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
import torch.nn.functional as F

from common import (
    enable_fast_cuda_math,
    get_autocast_dtype,
    get_best_device,
    make_optimizer,
    save_result_summary,
)
from continuum4.config import baseline_micro, c4_micro_v4, c4_tiny
from continuum4.diagnostics import count_parameters
from continuum4.model import BaselineMoEModel, Continuum4Model
from continuum4.routing import AuxLossFreeMoE


def benchmark_arm(
    name: str,
    model: torch.nn.Module,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    warmup_steps: int,
    timed_steps: int,
    device: torch.device,
    compile_model: bool = False,
) -> Dict[str, Any]:
    enable_fast_cuda_math(device)
    amp_dtype = get_autocast_dtype(device)
    raw_model = model.to(device).train()
    params = count_parameters(raw_model)

    run_model: torch.nn.Module = raw_model
    compiled_ok = False
    if compile_model and device.type == "cuda":
        try:
            run_model = torch.compile(raw_model, dynamic=True)
            compiled_ok = True
        except Exception as exc:
            print(f"[{name}] torch.compile failed ({exc}); measuring eager.")

    opt = make_optimizer(raw_model, lr=3e-4)
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    def _one_step() -> None:
        opt.zero_grad(set_to_none=True)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)
                loss = out.loss
        else:
            out = run_model(x, targets=y, return_diagnostics=False, need_logits=False)
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if hasattr(raw_model, "post_optimizer_step"):
            raw_model.post_optimizer_step(return_metrics=False)

    t_warm = time.perf_counter()
    for _ in range(max(warmup_steps, 1)):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    warmup_sec = time.perf_counter() - t_warm

    t0 = time.perf_counter()
    for _ in range(max(timed_steps, 1)):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    total_tokens = batch_size * seq_len * max(timed_steps, 1)
    tok_s = total_tokens / max(elapsed, 1e-6)
    ms_step = 1000.0 * elapsed / max(timed_steps, 1)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    moe_layers = [m for m in raw_model.modules() if isinstance(m, AuxLossFreeMoE)]
    grouped_active = sum(1 for m in moe_layers if m._grouped_mm_ok is True)

    rec = {
        "compiled": compiled_ok,
        "params": params,
        "warmup_sec": round(warmup_sec, 2),
        "timed_sec": round(elapsed, 3),
        "ms_per_step": round(ms_step, 2),
        "tok_per_sec": round(tok_s, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "grouped_mm_layers": f"{grouped_active}/{len(moe_layers)}",
        "grouped_mm_active": grouped_active > 0 and grouped_active == len(moe_layers),
    }
    print(
        f"[{name}{' (compiled)' if compiled_ok else ''}] "
        f"{rec['tok_per_sec']:,.0f} tok/s | {rec['ms_per_step']:.1f} ms/step | "
        f"VRAM={rec['peak_vram_mb']:.0f} MB | grouped_mm={rec['grouped_mm_layers']}"
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 0 v4: GPU Throughput & grouped_mm Check")
    parser.add_argument("--preset", choices=["tiny", "micro"], default="micro")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--timed-steps", type=int, default=12)
    parser.add_argument("--compile", action="store_true", help="Benchmark with torch.compile(dynamic=True)")
    parser.add_argument("--compare-compile", action="store_true", help="Run both eager and compiled passes")
    parser.add_argument("--skip-arms", type=str, default="", help="Comma-separated arm names to skip")
    parser.add_argument("--out", type=str, default="runs/exp0_v4_speed_check.json")
    args = parser.parse_args()

    device = get_best_device()
    enable_fast_cuda_math(device)
    vocab_size = 256 if args.preset == "tiny" else 50257

    hw: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "has_F_grouped_mm": hasattr(F, "grouped_mm"),
        "autocast_dtype": str(get_autocast_dtype(device)),
    }
    if device.type == "cuda":
        cap = torch.cuda.get_device_capability(device)
        hw.update({
            "gpu_name": torch.cuda.get_device_name(device),
            "sm_capability": f"{cap[0]}.{cap[1]}",
            "total_vram_gb": round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        })
    print(f"Hardware: {hw}")

    def build_models():
        if args.preset == "tiny":
            tf_c = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
            kda_c = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, n_routed_experts=4, moe_expert_dim=128)
            mk = lambda **kw: c4_tiny(
                vocab_size=vocab_size, max_seq_len=args.seq_len,
                use_engram=False, use_dynamic_chunking=False, chunking_mode="none",
                fast_write_surprise_only=False, **kw,
            )
        else:
            tf_c = baseline_micro("transformer_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
            kda_c = baseline_micro("kda_moe", vocab_size=vocab_size, max_seq_len=args.seq_len)
            mk = lambda **kw: c4_micro_v4(vocab_size=vocab_size, max_seq_len=args.seq_len, **kw)

        return [
            ("Baseline-Transformer-MoE", lambda: BaselineMoEModel(tf_c)),
            ("Baseline-KDA-MoE", lambda: BaselineMoEModel(kda_c)),
            ("C4v4-NoChunk-K1-CE", lambda: Continuum4Model(mk(phase=1, use_sigreg=False, use_world_model=False, use_ulacet_memory=False))),
            ("C4v4-NoChunk-K1-SIGReg", lambda: Continuum4Model(mk(phase=1, use_sigreg=True, use_world_model=True, use_ulacet_memory=False))),
            ("C4v4-NoChunk-K2-Uniform", lambda: Continuum4Model(mk(phase=2, max_loops=2, depth_routing_mode="uniform", trm_detached_loops=False, use_sigreg=False, use_world_model=False, use_ulacet_memory=False))),
            ("C4v4-NoChunk-K4-Gap", lambda: Continuum4Model(mk(phase=2, max_loops=4, depth_routing_mode="predictive_gap", trm_detached_loops=True, use_sigreg=False, use_world_model=False, use_ulacet_memory=False))),
            ("C4v4-NoChunk-Phase3", lambda: Continuum4Model(mk(phase=3, max_loops=2, depth_routing_mode="uniform", fast_chunk_concepts=128))),
        ]

    skip_set = {s.strip() for s in args.skip_arms.split(",") if s.strip()}
    modes = [False, True] if args.compare_compile else [args.compile]
    results: Dict[str, Any] = {}

    for use_compile in modes:
        for name, factory in build_models():
            if name in skip_set:
                continue
            key = f"{name}__compiled" if (args.compare_compile and use_compile) else name
            torch.manual_seed(42)
            m = factory()
            results[key] = benchmark_arm(
                name=key,
                model=m,
                vocab_size=vocab_size,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                warmup_steps=args.warmup_steps,
                timed_steps=args.timed_steps,
                device=device,
                compile_model=use_compile,
            )
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

    all_grouped = all(v["grouped_mm_active"] for v in results.values()) if (device.type == "cuda" and results) else None
    summary = {
        "experiment": "Exp0_v4_Speed_and_GroupedMM_Audit",
        "hardware": hw,
        "config": vars(args),
        "verdict": {
            "all_arms_grouped_mm_active": all_grouped,
            "note": "Expected True on CUDA SM >= 8.0 BF16 (including 10/10 on both baselines!).",
        },
        "arms": results,
    }
    save_result_summary(summary, args.out)


if __name__ == "__main__":
    main()
