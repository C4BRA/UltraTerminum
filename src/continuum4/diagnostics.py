"""Parameter accounting, active-compute FLOP estimators, and automated kill-criteria checks."""

from __future__ import annotations

from typing import Dict

import torch.nn as nn

from continuum4.model import BaselineMoEModel, Continuum4Model


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total, neural-HBM, CPU-offloadable Engram, and estimated active parameters."""
    total = sum(p.numel() for p in model.parameters())
    engram_tables = 0
    if isinstance(model, Continuum4Model) and model.engram is not None:
        engram_tables = sum(p.numel() for p in model.engram.tables.parameters())

    neural_hbm = total - engram_tables

    # Estimate active parameters per forward pass (accounting for MoE top-k sparsity)
    inactive_routed = 0
    for mod in model.modules():
        if hasattr(mod, "routed_param_count") and hasattr(mod, "top_k") and hasattr(mod, "n_routed_experts"):
            routed_params = mod.routed_param_count()
            frac_inactive = max(0.0, 1.0 - (mod.top_k / max(mod.n_routed_experts, 1)))
            inactive_routed += int(routed_params * frac_inactive)
        elif hasattr(mod, "routed_experts") and hasattr(mod, "top_k") and hasattr(mod, "n_routed_experts"):
            routed_params = sum(p.numel() for p in mod.routed_experts.parameters())
            frac_inactive = max(0.0, 1.0 - (mod.top_k / max(mod.n_routed_experts, 1)))
            inactive_routed += int(routed_params * frac_inactive)

    active_neural = neural_hbm - inactive_routed
    return {
        "total_params": total,
        "neural_hbm_params": neural_hbm,
        "engram_table_params": engram_tables,
        "active_neural_params": active_neural,
    }


def evaluate_test_a_verdict(
    baseline_val_ppl: float,
    c4_nosig_val_ppl: float,
    c4_sigreg_val_ppl: float,
    c4_sigreg_eff_rank_ratio: float,
) -> Dict[str, object]:
    """Evaluate Kill-Test A: Does SIGReg + World Model coexist cleanly with CE?"""
    degradation_vs_nosig_pct = 100.0 * (c4_sigreg_val_ppl - c4_nosig_val_ppl) / max(c4_nosig_val_ppl, 1e-6)
    degradation_vs_base_pct = 100.0 * (c4_sigreg_val_ppl - baseline_val_ppl) / max(baseline_val_ppl, 1e-6)
    no_collapse = c4_sigreg_eff_rank_ratio >= 0.40
    ce_compatible = degradation_vs_nosig_pct <= 3.0

    passed = no_collapse and ce_compatible
    return {
        "test": "Test_A_SIGReg_vs_CE",
        "passed": passed,
        "degradation_vs_nosig_pct": round(degradation_vs_nosig_pct, 3),
        "degradation_vs_baseline_pct": round(degradation_vs_base_pct, 3),
        "eff_rank_ratio": round(c4_sigreg_eff_rank_ratio, 4),
        "verdict": (
            "PASS: Collapse-free SIGReg world manifold coexists cleanly with Tier 0 CE."
            if passed
            else (
                "PIVOT: CE/SIGReg interference >3% or rank drop; inspect C4-DetachedAdapter arm."
            )
        ),
    }
