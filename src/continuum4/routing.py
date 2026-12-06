"""Pillar 4: Sparse Conditional Routing without Auxiliary-Loss Gradient Pollution.

Implements:
    - AuxLossFreeMoE: DeepSeek-style shared + routed SwiGLU experts balanced via
      out-of-graph primal-dual bias updates (zero auxiliary loss gradients fighting
      JEPA / fast-weight objectives).
    - CausalBucketedDepthRouter: Strictly causal primal-dual depth gate that locks
      onto fixed per-loop activation budgets [100%, 50%, 25%, 12.5%] with zero
      future leakage across tokens/concepts.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUExpert(nn.Module):
    """Compact SwiGLU feed-forward expert."""

    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class AuxLossFreeMoE(nn.Module):
    """Shared + Routed Sparse MoE with DeepSeek Auxiliary-Loss-Free Primal-Dual Balancing.

    Routing scores for selection use (raw_affinity + expert_bias), while output
    combination weights come strictly from clean raw_affinity (unpolluted gradients).
    Call `update_load_balance_biases()` after each optimizer step.
    """

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_routed_experts: int = 8,
        n_shared_experts: int = 1,
        top_k: int = 2,
        bias_lr: float = 0.005,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_expert = d_expert
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.top_k = min(top_k, n_routed_experts)
        self.bias_lr = bias_lr

        self.router = nn.Linear(d_model, n_routed_experts, bias=False)
        self.shared_experts = nn.ModuleList(
            [SwiGLUExpert(d_model, d_expert) for _ in range(n_shared_experts)]
        )
        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(d_model, d_expert) for _ in range(n_routed_experts)]
        )

        # Out-of-graph primal-dual load-balancing bias
        self.register_buffer("expert_bias", torch.zeros(n_routed_experts, dtype=torch.float32))
        self.register_buffer("_last_load_frac", torch.full((n_routed_experts,), 1.0 / n_routed_experts))
        self._pending_counts: Optional[torch.Tensor] = None
        self._pending_total: float = 0.0

    def forward(
        self,
        x: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass over arbitrary leading dimensions (..., D)."""
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)  # (N, D)

        if active_mask is not None:
            valid = active_mask.bool().reshape(-1)
            if not valid.any():
                return torch.zeros_like(x)
            x_act = x_flat[valid]
        else:
            valid = None
            x_act = x_flat

        n_act = x_act.shape[0]
        # 1. Shared experts (always active for common patterns)
        shared_out = torch.zeros_like(x_act)
        for exp in self.shared_experts:
            shared_out = shared_out + exp(x_act)

        # 2. Routed experts with aux-loss-free biased selection
        raw_logits = self.router(x_act)  # (N_act, E)
        raw_scores = torch.sigmoid(raw_logits.float())  # DeepSeek-V3 sigmoid affinity

        biased_scores = raw_scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N_act, K)

        # Clean weights from unbiased raw_scores (zero balancing gradient contamination)
        topk_raw = torch.gather(raw_scores, dim=-1, index=topk_idx)
        topk_weights = (topk_raw / topk_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(x_act.dtype)

        # Accumulate load stats for out-of-graph primal-dual update
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_routed_experts
                ).float()
                if self._pending_counts is None:
                    self._pending_counts = counts
                else:
                    self._pending_counts = self._pending_counts + counts
                self._pending_total += float(n_act * self.top_k)

        # Dispatch cleanly per expert (dense sub-GEMMs per expert; zero padded waste)
        routed_out = torch.zeros_like(x_act)
        for e_idx, expert in enumerate(self.routed_experts):
            token_pos, slot_pos = torch.where(topk_idx == e_idx)
            if token_pos.numel() == 0:
                continue
            exp_in = x_act[token_pos]
            exp_out = expert(exp_in)
            w = topk_weights[token_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, token_pos, (exp_out * w).to(routed_out.dtype))

        combined = shared_out + routed_out

        if valid is not None:
            out_flat = torch.zeros_like(x_flat)
            out_flat[valid] = combined
            return out_flat.reshape(orig_shape)
        return combined.reshape(orig_shape)

    @torch.no_grad()
    def update_load_balance_biases(self) -> Dict[str, float]:
        """Primal-dual step on expert_bias outside autograd."""
        if self._pending_counts is None or self._pending_total <= 0.0:
            return self.load_metrics()
        load_frac = self._pending_counts / self._pending_total
        target = 1.0 / self.n_routed_experts
        # Increase bias for underloaded experts, decrease for overloaded experts
        error = target - load_frac
        self.expert_bias.add_(self.bias_lr * torch.sign(error))
        # Keep zero-mean to avoid drift
        self.expert_bias.sub_(self.expert_bias.mean())
        self._last_load_frac.copy_(load_frac)
        self._pending_counts = None
        self._pending_total = 0.0
        return self.load_metrics()

    @torch.no_grad()
    def load_metrics(self) -> Dict[str, float]:
        lf = self._last_load_frac
        mean = lf.mean().clamp_min(1e-8)
        cv = float((lf.std(unbiased=False) / mean).item())
        dead = float((lf < (0.05 / self.n_routed_experts)).sum().item())
        return {
            "load_cv": cv,
            "min_load": float(lf.min().item()),
            "max_load": float(lf.max().item()),
            "dead_experts": dead,
        }


class CausalBucketedDepthRouter(nn.Module):
    """Strictly causal adaptive depth gate with primal-dual target-capacity tracking.

    Guarantees ZERO future leakage:
        Decision for concept t uses ONLY local priority pi_t (which depends only
        on <= t) compared against a scalar threshold buffer theta_k updated strictly
        between optimizer steps (out-of-graph).

    Supports four ablation modes for Experiment 2 (Kill-Test B):
        - "predictive_gap": pi_t = s_t + gamma * ||Delta H||  (Continuum-4 proposed)
        - "learned_mor":    pi_t = learned linear router on lane state (MoR baseline)
        - "uniform":        all valid concepts run up to max_loops
        - "random":         random Bernoulli mask matching target_fracs (control)
    """

    def __init__(
        self,
        d_model: int,
        max_loops: int = 4,
        target_fracs: Tuple[float, ...] = (1.0, 0.50, 0.25, 0.125),
        mode: Literal["predictive_gap", "learned_mor", "uniform", "random"] = "predictive_gap",
        delta_weight: float = 0.25,
        bias_lr: float = 0.02,
    ) -> None:
        super().__init__()
        self.max_loops = max_loops
        self.mode = mode
        self.delta_weight = delta_weight
        self.bias_lr = bias_lr

        # Pad or trim target_fracs to match max_loops
        fracs = list(target_fracs[:max_loops])
        while len(fracs) < max_loops:
            fracs.append(fracs[-1] * 0.5)
        # Initialize thresholds near realistic initial surprise quantiles for fast lock-on
        init_thresh = [0.0] + [0.65 + 0.25 * (k - 1) for k in range(1, max_loops)]
        self.register_buffer("target_fracs", torch.tensor(fracs, dtype=torch.float32))
        self.register_buffer("thresholds", torch.tensor(init_thresh, dtype=torch.float32))
        self.register_buffer("last_active_fracs", torch.tensor(fracs, dtype=torch.float32))

        if mode == "learned_mor":
            self.mor_router = nn.Linear(d_model, 1, bias=True)
        else:
            self.mor_router = None

        self._pending_active: Dict[int, float] = {}
        self._pending_valid: Dict[int, float] = {}

    def compute_priority(
        self,
        surprise: torch.Tensor,
        state_delta_norm: torch.Tensor,
        lane_summary: torch.Tensor,
    ) -> torch.Tensor:
        """Compute strictly local causal priority score (B, M)."""
        if self.mode == "predictive_gap":
            return surprise.detach() + self.delta_weight * state_delta_norm.detach()
        if self.mode == "learned_mor":
            assert self.mor_router is not None
            return self.mor_router(lane_summary).squeeze(-1)
        if self.mode == "random":
            return torch.rand_like(surprise)
        return torch.ones_like(surprise)

    def select_active_mask(
        self,
        loop_idx: int,
        priority: torch.Tensor,
        prev_active_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        unbounded_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (active_mask (B, M) bool, soft_gate (B, M) float) for recursion loop `loop_idx`.

        Nesting invariant: a concept can only enter loop k if it was active in loop k-1.
        Loop 0 is always 100% active on valid concepts.
        """
        valid = valid_mask.bool()
        if loop_idx == 0 or self.mode == "uniform":
            return valid, valid.to(priority.dtype)

        prev = prev_active_mask.bool() & valid

        if unbounded_threshold is not None:
            thresh = float(unbounded_threshold)
            active = prev & (priority >= thresh)
            gate = torch.sigmoid((priority - thresh) * 4.0) * active.to(priority.dtype)
            return active, gate

        if self.mode == "random":
            target = float(self.target_fracs[loop_idx].item())
            prev_target = max(float(self.target_fracs[loop_idx - 1].item()), 1e-6)
            cond_p = min(max(target / prev_target, 0.0), 1.0)
            active = prev & (priority >= (1.0 - cond_p))
            return active, active.to(priority.dtype)

        thresh = self.thresholds[loop_idx]
        active = prev & (priority >= thresh)

        # Differentiable straight-through soft gate for learned_mor; clean smooth gate for gap
        if self.mode == "learned_mor":
            soft = torch.sigmoid(priority - thresh)
            hard = active.to(priority.dtype)
            gate = hard + (soft - soft.detach())
        else:
            gate = active.to(priority.dtype)

        if self.training:
            with torch.no_grad():
                n_act = float(active.sum().item())
                n_val = float(valid.sum().item())
                self._pending_active[loop_idx] = self._pending_active.get(loop_idx, 0.0) + n_act
                self._pending_valid[loop_idx] = self._pending_valid.get(loop_idx, 0.0) + n_val

        return active, gate

    @torch.no_grad()
    def update_thresholds(self) -> Dict[str, float]:
        """Primal-dual update of causal depth thresholds to hit target compute fractions."""
        stats: Dict[str, float] = {}
        for k in range(1, self.max_loops):
            n_val = self._pending_valid.get(k, 0.0)
            if n_val > 0.0:
                actual = self._pending_active.get(k, 0.0) / n_val
                target = float(self.target_fracs[k].item())
                # If too many active (actual > target), raise threshold; else lower it
                self.thresholds[k] = self.thresholds[k] + self.bias_lr * (actual - target)
                self.last_active_fracs[k] = actual
            stats[f"loop{k}_active_frac"] = float(self.last_active_fracs[k].item())
            stats[f"loop{k}_thresh"] = float(self.thresholds[k].item())
        self._pending_active.clear()
        self._pending_valid.clear()
        return stats
