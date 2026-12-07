"""Pillar 4: Sparse Conditional Routing without Auxiliary-Loss Gradient Pollution.

Zero-Sync GPU-Optimized Implementation:
    - AuxLossFreeMoE: Uses stacked 3D expert weight tensors (E, D, 2H) and (E, H, D).
      * On CUDA SM >= 8.0 (L4 / A100 / H100) in BF16: dispatches ALL experts in ONE
        fused `torch.nn.functional.grouped_mm` call with on-device int32 offsets
        (ZERO GPU->CPU syncs, ZERO token dropping, exact top-k FLOPs!).
      * Fallback (CPU / MPS / T4 / FP32): zero-sync exact masked batched GEMM (zero
        `torch.where` host synchronization stalls!).
    - CausalBucketedDepthRouter: Strictly causal primal-dual depth gate using purely
      on-device tensor accumulators (zero `.item()` stalls inside forward!).
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_HAS_GROUPED_MM = hasattr(F, "grouped_mm")


def _is_cuda_bf16_autocast(x: torch.Tensor) -> bool:
    """Return True when CUDA BF16 autocast is active (even if residual tensor x stayed FP32)."""
    if not x.is_cuda:
        return False
    try:
        return bool(torch.is_autocast_enabled("cuda")) and (
            torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
    except TypeError:
        return bool(torch.is_autocast_enabled()) and (
            torch.get_autocast_gpu_dtype() == torch.bfloat16
        )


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

        # Stacked 3D routed expert weights for zero-sync grouped_mm / batched einsum
        self.routed_w_gate_up = nn.Parameter(torch.empty(n_routed_experts, d_model, 2 * d_expert))
        self.routed_w_down = nn.Parameter(torch.empty(n_routed_experts, d_expert, d_model))
        self._init_routed_weights()

        # Out-of-graph primal-dual load-balancing bias & on-device accumulators (zero .item() stalls!)
        self.register_buffer("expert_bias", torch.zeros(n_routed_experts, dtype=torch.float32))
        self.register_buffer("_last_load_frac", torch.full((n_routed_experts,), 1.0 / n_routed_experts))
        self.register_buffer("_pending_counts", torch.zeros(n_routed_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_pending_total", torch.zeros((), dtype=torch.float32), persistent=False)

        self._grouped_mm_ok: Optional[bool] = None

    def _init_routed_weights(self) -> None:
        # Match nn.Linear Kaiming uniform initialization per expert
        bound_in = 1.0 / math.sqrt(self.d_model)
        bound_hid = 1.0 / math.sqrt(self.d_expert)
        nn.init.uniform_(self.routed_w_gate_up, -bound_in, bound_in)
        nn.init.uniform_(self.routed_w_down, -bound_hid, bound_hid)

    def routed_param_count(self) -> int:
        return self.routed_w_gate_up.numel() + self.routed_w_down.numel()

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        if not _HAS_GROUPED_MM or not x.is_cuda:
            return False
        if x.dtype != torch.bfloat16 and not _is_cuda_bf16_autocast(x):
            return False
        if (self.d_model % 16 != 0) or (self.d_expert % 16 != 0):
            return False
        if self._grouped_mm_ok is not None:
            return self._grouped_mm_ok
        major, _ = torch.cuda.get_device_capability(x.device)
        if major < 8:
            self._grouped_mm_ok = False
            return False
        # One-time tiny probe verifying CUDA SM + empty-expert offs support (avoids runtime surprises!)
        try:
            ta = torch.zeros((4, 16), device=x.device, dtype=torch.bfloat16)
            tb = torch.zeros((2, 16, 16), device=x.device, dtype=torch.bfloat16)
            toffs = torch.tensor([4, 4], device=x.device, dtype=torch.int32)
            _ = F.grouped_mm(ta, tb, offs=toffs)
            self._grouped_mm_ok = True
        except Exception:
            self._grouped_mm_ok = False
        return self._grouped_mm_ok

    def _dispatch_grouped_mm(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Exact top-k dispatch in 2 fused CUTLASS grouped_mm kernels with ZERO CPU sync."""
        n_tok, d = x_flat.shape
        k = self.top_k
        e = self.n_routed_experts

        # Flatten (N, K) -> (N*K,) and sort tokens by assigned expert ID on GPU
        flat_exp = topk_idx.reshape(-1)  # (N*K,)
        flat_w = topk_weights.reshape(-1, 1)  # (N*K, 1)
        order = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[order]
        orig_tok_idx = torch.div(order, k, rounding_mode="floor")

        # On-device int32 group end-offsets (length E) — NEVER synced to host!
        counts = torch.bincount(sorted_exp, minlength=e)
        offs = counts.cumsum(0, dtype=torch.int32)

        sorted_x = x_flat[orig_tok_idx].to(torch.bfloat16).contiguous()  # (N*K, D) bf16
        w_gu = self.routed_w_gate_up.to(torch.bfloat16)
        w_dn = self.routed_w_down.to(torch.bfloat16)

        gu = F.grouped_mm(sorted_x, w_gu, offs=offs)  # (N*K, 2H)
        gate, up = gu.chunk(2, dim=-1)
        hid = F.silu(gate) * up
        exp_out = F.grouped_mm(hid, w_dn, offs=offs)  # (N*K, D)

        out_dtype = torch.bfloat16 if (x_flat.dtype == torch.bfloat16 or _is_cuda_bf16_autocast(x_flat)) else x_flat.dtype
        weighted = (exp_out * flat_w[order].to(exp_out.dtype)).to(out_dtype)
        out = torch.zeros(x_flat.shape, device=x_flat.device, dtype=out_dtype)
        out.index_add_(0, orig_tok_idx, weighted)
        return out

    def _dispatch_dense_batched(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        active_flat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Zero-sync exact fallback using batched 3D weights (no torch.where host stalls!)."""
        n_tok = x_flat.shape[0]
        e = self.n_routed_experts
        # Dense sparse weight matrix (N, E) with only top_k non-zero entries per token
        w_sparse = x_flat.new_zeros((n_tok, e))
        w_sparse.scatter_(-1, topk_idx, topk_weights)
        if active_flat is not None:
            w_sparse = w_sparse * active_flat.to(w_sparse.dtype).unsqueeze(-1)

        # Accumulate per expert in a small static loop over E (zero sync, tiny peak activation memory!)
        w_gu = self.routed_w_gate_up.to(x_flat.dtype)
        w_dn = self.routed_w_down.to(x_flat.dtype)
        out = torch.zeros_like(x_flat)
        for ei in range(e):
            gu = torch.matmul(x_flat, w_gu[ei])  # (N, 2H)
            gate, up = gu.chunk(2, dim=-1)
            eo = torch.matmul(F.silu(gate) * up, w_dn[ei])  # (N, D)
            out = out + eo * w_sparse[:, ei : ei + 1]
        return out

    def forward(
        self,
        x: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass over arbitrary leading dimensions (..., D) with ZERO GPU->CPU sync."""
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model)  # (N, D)
        active_flat = active_mask.bool().reshape(-1) if active_mask is not None else None

        # 1. Shared experts (avoid allocating an extra zeroed FP32 tensor when shared >= 1)
        shared_out: Optional[torch.Tensor] = None
        for exp in self.shared_experts:
            e_out = exp(x_flat)
            shared_out = e_out if shared_out is None else (shared_out + e_out)

        # 2. Routed experts with aux-loss-free biased selection
        raw_logits = self.router(x_flat)  # (N, E)
        raw_scores = torch.sigmoid(raw_logits.float())
        biased_scores = raw_scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N, K)

        # Clean weights from unbiased raw_scores (zero balancing gradient contamination)
        topk_raw = torch.gather(raw_scores, dim=-1, index=topk_idx)
        topk_weights = (topk_raw / topk_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(x_flat.dtype)
        if active_flat is not None:
            topk_weights = topk_weights * active_flat.to(topk_weights.dtype).unsqueeze(-1)

        # Purely on-device load accumulation via scatter_add_ (NO F.one_hot — avoids C++ bounds .item() sync!)
        if self.training:
            with torch.no_grad():
                flat_idx = topk_idx.reshape(-1)
                if active_flat is not None:
                    src = active_flat.float().unsqueeze(1).expand_as(topk_idx).reshape(-1)
                    total = src.sum()
                else:
                    src = torch.ones_like(flat_idx, dtype=torch.float32)
                    total = float(flat_idx.numel())
                self._pending_counts.scatter_add_(0, flat_idx, src)
                self._pending_total.add_(total)

        # 3. Zero-sync expert dispatch
        if self._can_use_grouped_mm(x_flat):
            routed_out = self._dispatch_grouped_mm(x_flat, topk_idx, topk_weights)
        else:
            routed_out = self._dispatch_dense_batched(x_flat, topk_idx, topk_weights, active_flat)

        combined = routed_out if shared_out is None else (shared_out + routed_out.to(shared_out.dtype))
        if active_flat is not None:
            combined = combined * active_flat.to(combined.dtype).unsqueeze(-1)
        return combined.reshape(orig_shape)

    @torch.no_grad()
    def update_load_balance_biases(self, return_metrics: bool = False) -> Dict[str, float]:
        """Purely on-device primal-dual step on expert_bias outside autograd."""
        denom = self._pending_total.clamp_min(1.0)
        has_data = (self._pending_total > 0.0).float()
        load_frac = self._pending_counts / denom
        target = 1.0 / self.n_routed_experts
        delta = self.bias_lr * torch.sign(target - load_frac) * has_data
        self.expert_bias.add_(delta)
        self.expert_bias.sub_(self.expert_bias.mean())
        self._last_load_frac.copy_(torch.where(self._pending_total > 0.0, load_frac, self._last_load_frac))
        self._pending_counts.zero_()
        self._pending_total.zero_()
        return self.load_metrics() if return_metrics else {}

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
    """Strictly causal adaptive depth gate with zero-sync on-device primal-dual tracking."""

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

        fracs = list(target_fracs[:max_loops])
        while len(fracs) < max_loops:
            fracs.append(fracs[-1] * 0.5)
        self._target_fracs_py = fracs

        init_thresh = [0.0] + [0.65 + 0.25 * (k - 1) for k in range(1, max_loops)]
        self.register_buffer("target_fracs", torch.tensor(fracs, dtype=torch.float32))
        self.register_buffer("thresholds", torch.tensor(init_thresh, dtype=torch.float32))
        self.register_buffer("last_active_fracs", torch.tensor(fracs, dtype=torch.float32))
        # On-device accumulators (ZERO .item() stalls inside forward!)
        self.register_buffer("_pending_active", torch.zeros(max_loops, dtype=torch.float32), persistent=False)
        self.register_buffer("_pending_valid", torch.zeros(max_loops, dtype=torch.float32), persistent=False)

        if mode == "learned_mor":
            self.mor_router = nn.Linear(d_model, 1, bias=True)
        else:
            self.mor_router = None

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
        """Return (active_mask (B, M) bool, soft_gate (B, M) float) with ZERO host sync."""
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
            target = self._target_fracs_py[loop_idx]
            prev_target = max(self._target_fracs_py[loop_idx - 1], 1e-6)
            cond_p = min(max(target / prev_target, 0.0), 1.0)
            active = prev & (priority >= (1.0 - cond_p))
            return active, active.to(priority.dtype)

        thresh = self.thresholds[loop_idx]
        active = prev & (priority >= thresh)

        if self.mode == "learned_mor":
            soft = torch.sigmoid(priority - thresh)
            hard = active.to(priority.dtype)
            gate = hard + (soft - soft.detach())
        else:
            gate = active.to(priority.dtype)

        if self.training:
            with torch.no_grad():
                self._pending_active[loop_idx].add_(active.float().sum())
                self._pending_valid[loop_idx].add_(valid.float().sum())

        return active, gate

    @torch.no_grad()
    def update_thresholds(self, return_metrics: bool = False) -> Dict[str, float]:
        """Purely on-device primal-dual update of causal depth thresholds."""
        has_data = self._pending_valid > 0.0
        actual = self._pending_active / self._pending_valid.clamp_min(1.0)
        step = self.bias_lr * (actual - self.target_fracs) * has_data.float()
        # Loop 0 threshold stays fixed at 0.0
        step[0] = 0.0
        self.thresholds.add_(step)
        self.last_active_fracs.copy_(torch.where(has_data, actual, self.last_active_fracs))
        self._pending_active.zero_()
        self._pending_valid.zero_()

        if not return_metrics:
            return {}
        stats: Dict[str, float] = {}
        for k in range(1, self.max_loops):
            stats[f"loop{k}_active_frac"] = float(self.last_active_fracs[k].item())
            stats[f"loop{k}_thresh"] = float(self.thresholds[k].item())
        return stats
