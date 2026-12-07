"""Exact Epps-Pulley Sketched Isotropic Gaussian Regularization (SIGReg) from LeJEPA.

Reference:
    Balestriero & LeCun, "LeJEPA: Provable and Scalable Self-Supervised Learning
    Without the Heuristics", arXiv:2511.08544 (Nov 2025).

Provides:
    - SIGRegLoss: Differentiable O(N) collapse-free regularizer anchoring latent
      embeddings to N(0, I_D) without EMA teachers or stop-gradients.
    - compute_collapse_diagnostics: Effective rank, covariance off-diagonal energy,
      mean norm, and variance statistics to detect dimensional collapse early.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class SIGRegLoss(nn.Module):
    """Sketched Isotropic Gaussian Regularization via Epps-Pulley quadrature."""

    def __init__(
        self,
        num_slices: int = 256,
        num_knots: int = 32,
        t_min: float = 0.2,
        t_max: float = 4.0,
        cov_weight: float = 0.25,
        var_weight: float = 1.0,
        max_ep_samples: int = 4096,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.cov_weight = cov_weight
        self.var_weight = var_weight
        self.max_ep_samples = max_ep_samples

        t_nodes = torch.linspace(t_min, t_max, num_knots, dtype=torch.float32)
        dt = (t_max - t_min) / max(num_knots - 1, 1)
        weights = torch.full((num_knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        target_cf = torch.exp(-0.5 * t_nodes.square())

        self.register_buffer("t_nodes", t_nodes, persistent=False)
        self.register_buffer("quad_weights", weights, persistent=False)
        self.register_buffer("target_cf", target_cf, persistent=False)

    def forward(
        self,
        z: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute SIGReg penalty on latent embeddings.

        Args:
            z: Embeddings of shape (..., D).
            mask: Optional boolean/float mask of shape (...) selecting valid positions.

        Returns:
            Scalar float32 loss tensor.
        """
        # Always disable autocast inside Epps-Pulley quadrature so matmul/cos/sin stay true float32
        dev_type = z.device.type if z.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_f = z.float()
            if mask is not None:
                valid = mask.bool().reshape(-1)
                z_flat = z_f.reshape(-1, z_f.shape[-1])[valid]
            else:
                z_flat = z_f.reshape(-1, z_f.shape[-1])

            n_samples, dim = z_flat.shape
            if n_samples < 4:
                return z_flat.new_zeros(())

            # Sample M random unit directions on S^(D-1)
            u = torch.randn(self.num_slices, dim, device=z_flat.device, dtype=torch.float32)
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            # Cap Epps-Pulley (M, N, K) tensor size on unchunked sequences (prevents ~1.6GB VRAM spike)
            # while still computing var_loss & cov_loss over the FULL z_flat batch!
            if self.max_ep_samples > 0 and n_samples > self.max_ep_samples:
                ep_idx = torch.randint(0, n_samples, (self.max_ep_samples,), device=z_flat.device)
                z_ep = z_flat[ep_idx]
            else:
                z_ep = z_flat

            # 1D projections: (M, N_ep)
            proj = torch.matmul(u, z_ep.transpose(0, 1))

            # Empirical characteristic function across frequency grid t_nodes: (M, N, K) -> (M, K)
            angles = proj.unsqueeze(-1) * self.t_nodes.view(1, 1, -1)
            ecf_real = torch.cos(angles).mean(dim=1)
            ecf_imag = torch.sin(angles).mean(dim=1)

            diff_real = ecf_real - self.target_cf.view(1, -1)
            integrand = diff_real.square() + ecf_imag.square()

            ep_per_slice = (integrand * self.quad_weights.view(1, -1)).sum(dim=-1)
            ep_loss = ep_per_slice.mean()

            # Exact Weak-SIGReg / VICReg spectral isotropy terms: eliminates low-rank
            # correlated subspace shortcuts in high-D (where random 1D slice variance can
            # still average to 1.0 while off-diagonal covariance explodes!).
            extra = ep_loss.new_zeros(())
            if (self.cov_weight > 0.0 or self.var_weight > 0.0) and n_samples > 8:
                centered = z_flat - z_flat.mean(dim=0, keepdim=True)
                if self.var_weight > 0.0:
                    std = torch.sqrt(centered.square().mean(dim=0) + 1e-4)
                    # Mean-zero + unit-std per coordinate (matches N(0, I_D))
                    var_loss = (std - 1.0).square().mean() + z_flat.mean(dim=0).square().mean()
                    extra = extra + self.var_weight * var_loss
                if self.cov_weight > 0.0:
                    cov = torch.matmul(centered.T, centered) / float(n_samples - 1)
                    off_diag = cov - torch.diag(torch.diagonal(cov))
                    # Scale by (1/D) * sum_{i!=j} cov_ij^2 so penalty is O(1) independent of D
                    cov_loss = off_diag.square().sum() / float(dim)
                    extra = extra + self.cov_weight * cov_loss

            return ep_loss + extra


@torch.no_grad()
def compute_collapse_diagnostics(
    z: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute geometric diagnostics on a batch of concept embeddings.

    A healthy isotropic Gaussian N(0, I_D) has:
        - effective_rank_ratio -> close to 0.7-1.0 (full rank; collapse drives it toward 0)
        - mean_var -> ~1.0
        - mean_norm_ratio (||z|| / sqrt(D)) -> ~1.0
        - off_diag_cov_rms -> close to 0
    """
    dev_type = z.device.type if z.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        z_f = z.detach().float()
        if mask is not None:
            z_flat = z_f.reshape(-1, z_f.shape[-1])[mask.bool().reshape(-1)]
        else:
            z_flat = z_f.reshape(-1, z_f.shape[-1])

        n, d = z_flat.shape
        if n < 4:
            return {
                "effective_rank": 0.0,
                "effective_rank_ratio": 0.0,
                "mean_var": 0.0,
                "mean_norm_ratio": 0.0,
                "off_diag_cov_rms": 0.0,
            }

        # Subsample if huge for cheap diagnostics
        if n > 2048:
            idx = torch.randperm(n, device=z_flat.device)[:2048]
            z_flat = z_flat[idx]
            n = 2048

        mean = z_flat.mean(dim=0, keepdim=True)
        centered = z_flat - mean
        cov = torch.matmul(centered.T, centered).float() / max(n - 1, 1)

        diag = torch.diagonal(cov)
        mean_var = float(diag.mean().item())
        off_diag = cov - torch.diag(diag)
        off_diag_rms = float(off_diag.square().mean().sqrt().item())

        # Effective rank = exp(entropy of normalized eigenvalues) — always true FP32
        eigvals = torch.linalg.eigvalsh(cov.float()).clamp_min(1e-12)
        probs = eigvals / eigvals.sum()
        entropy = -(probs * probs.log()).sum()
        eff_rank = float(torch.exp(entropy).item())
        eff_rank_ratio = eff_rank / float(d)

        mean_norm_ratio = float((z_flat.norm(dim=-1).mean() / (d ** 0.5)).item())

    return {
        "effective_rank": eff_rank,
        "effective_rank_ratio": eff_rank_ratio,
        "mean_var": mean_var,
        "mean_norm_ratio": mean_norm_ratio,
        "off_diag_cov_rms": off_diag_rms,
    }
