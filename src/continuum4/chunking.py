"""Strictly Causal Dynamic Concept Chunking & De-Chunking (H-Net style).

Reference:
    Hwang, Wang, Gu, "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"
    (arXiv:2507.07955, 2025).

GPU-Optimized Packing:
    Uses a single vectorized `scatter_add_` keyed by `concept_id = cumsum(boundaries) - 1`
    instead of per-batch `torch.nonzero` loops, eliminating B GPU->CPU synchronization
    stalls per microbatch with 100% identical mathematical output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from continuum4.mhc import RMSNorm


@dataclass
class ChunkPacket:
    """Packed concept representation + metadata needed for strictly causal de-chunking."""

    concepts: torch.Tensor            # (B, M_max, D_model)
    concept_mask: torch.Tensor        # (B, M_max) bool
    concept_probs: torch.Tensor       # (B, M_max) float in [0, 1]
    concept_id_per_tok: torch.Tensor  # (B, T) long in [0, M_max - 1]
    token_probs: torch.Tensor         # (B, T) float boundary probabilities
    boundaries: torch.Tensor          # (B, T) bool
    ratio_loss: torch.Tensor          # scalar H-Net target compression ratio loss
    compression_ratio: torch.Tensor   # 0-D tensor (avoid .item() stall on every microbatch!)


class DynamicConceptChunker(nn.Module):
    """Causal H-Net boundary router, vectorized concept packer, and EMA straight-through de-chunker."""

    def __init__(
        self,
        d_tok: int,
        d_model: int,
        target_ratio: float = 4.0,
        enabled: bool = True,
        mode: Literal["hnet", "fixed_stride", "none"] = "hnet",
    ) -> None:
        super().__init__()
        self.d_tok = d_tok
        self.d_model = d_model
        self.target_ratio = max(float(target_ratio), 1.0)
        self.mode: Literal["hnet", "fixed_stride", "none"] = "none" if (not enabled or self.target_ratio <= 1.0) else mode
        self.enabled = self.mode != "none"

        if self.mode == "hnet":
            self.q_router = nn.Linear(d_tok, d_tok, bias=False)
            self.k_router = nn.Linear(d_tok, d_tok, bias=False)
            nn.init.eye_(self.q_router.weight)
            nn.init.eye_(self.k_router.weight)
            self.boundary_bias = nn.Parameter(torch.zeros(1))
        else:
            self.q_router = None
            self.k_router = None
            self.boundary_bias = None

        # Pre-norm BEFORE linear projection so concepts stay free for SIGReg N(0, I_D)
        self.pre_core_norm = RMSNorm(d_tok)
        self.enc_to_core = nn.Linear(d_tok, d_model, bias=False)
        self.core_to_dec = nn.Linear(d_model, d_tok, bias=False)
        self.res_proj = nn.Linear(d_tok, d_tok, bias=False)

    def chunk(self, h_tok: torch.Tensor) -> ChunkPacket:
        """Compress causal token sequence (B, T, D_tok) into causal concepts (B, M_max, D_model)."""
        b, t, _ = h_tok.shape
        device = h_tok.device

        if self.mode == "none":
            concepts = self.enc_to_core(self.pre_core_norm(h_tok))
            mask = torch.ones((b, t), device=device, dtype=torch.bool)
            probs = torch.ones((b, t), device=device, dtype=h_tok.dtype)
            cid = torch.arange(t, device=device, dtype=torch.long).unsqueeze(0).expand(b, t)
            return ChunkPacket(
                concepts=concepts,
                concept_mask=mask,
                concept_probs=probs,
                concept_id_per_tok=cid,
                token_probs=probs,
                boundaries=mask,
                ratio_loss=h_tok.new_zeros(()),
                compression_ratio=torch.ones((), device=device, dtype=torch.float32),
            )

        if self.mode == "fixed_stride":
            # Strictly causal deterministic stride pooling: ZERO router, ZERO padding, ZERO host sync!
            stride = max(int(round(self.target_ratio)), 1)
            pos = torch.arange(0, t, stride, device=device, dtype=torch.long)
            m = pos.numel()
            h_core_sel = self.enc_to_core(self.pre_core_norm(h_tok[:, pos, :]))  # (B, M, D_model)
            mask = torch.ones((b, m), device=device, dtype=torch.bool)
            c_probs = torch.ones((b, m), device=device, dtype=h_tok.dtype)
            t_probs = torch.ones((b, t), device=device, dtype=h_tok.dtype)
            boundaries = torch.zeros((b, t), device=device, dtype=torch.bool)
            boundaries[:, pos] = True
            cid = (torch.arange(t, device=device, dtype=torch.long) // stride).unsqueeze(0).expand(b, t)
            return ChunkPacket(
                concepts=h_core_sel,
                concept_mask=mask,
                concept_probs=c_probs,
                concept_id_per_tok=cid,
                token_probs=t_probs,
                boundaries=boundaries,
                ratio_loss=h_tok.new_zeros(()),
                compression_ratio=torch.tensor(float(t) / float(max(m, 1)), device=device, dtype=torch.float32),
            )

        q = F.normalize(self.q_router(h_tok).float(), p=2, dim=-1)
        k = F.normalize(self.k_router(h_tok).float(), p=2, dim=-1)

        if t > 1:
            cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
            p_rest = torch.clamp(0.5 * (1.0 - cos_sim) + self.boundary_bias, min=1e-4, max=1.0 - 1e-4)
            p_first = torch.ones((b, 1), device=device, dtype=torch.float32)
            p = torch.cat([p_first, p_rest], dim=1)
        else:
            p = torch.ones((b, 1), device=device, dtype=torch.float32)

        boundaries = p >= 0.5
        boundaries[:, 0] = True

        # Exact H-Net ratio loss guiding actual fraction F & expected fraction G toward 1/N
        n_target = self.target_ratio
        F_frac = boundaries.float().mean()
        G_frac = p.mean()
        ratio_loss = (n_target / (n_target - 1.0)) * (
            (n_target - 1.0) * F_frac * G_frac + (1.0 - F_frac) * (1.0 - G_frac)
        )

        # Strictly causal concept index per token: cumsum(boundaries) - 1
        concept_id = torch.cumsum(boundaries.long(), dim=1) - 1  # (B, T)
        counts = boundaries.long().sum(dim=1)  # (B,)

        # Single dynamic length scalar (eliminates B per-item torch.nonzero syncs!)
        m_max = int(counts.max().item())

        # Vectorized scatter_add_ packing: each unique concept_id has EXACTLY one token
        # where boundaries[b, t] == True, so masking non-boundary tokens yields exact packing!
        h_core_all = self.enc_to_core(self.pre_core_norm(h_tok))  # (B, T, D_model)
        b_mask_d = boundaries.to(h_core_all.dtype).unsqueeze(-1)
        concepts = h_core_all.new_zeros((b, m_max, self.d_model))
        cid_exp = concept_id.unsqueeze(-1).expand(-1, -1, self.d_model)
        concepts.scatter_add_(1, cid_exp, h_core_all * b_mask_d)

        concept_probs = p.new_zeros((b, m_max))
        concept_probs.scatter_add_(1, concept_id, p * boundaries.float())

        pos_grid = torch.arange(m_max, device=device, dtype=torch.long).unsqueeze(0)
        concept_mask = pos_grid < counts.unsqueeze(1)  # (B, M_max) bool

        actual_ratio = float(b * t) / counts.float().sum().clamp_min(1.0)

        return ChunkPacket(
            concepts=concepts,
            concept_mask=concept_mask,
            concept_probs=concept_probs.to(h_tok.dtype),
            concept_id_per_tok=concept_id,
            token_probs=p.to(h_tok.dtype),
            boundaries=boundaries,
            ratio_loss=ratio_loss,
            compression_ratio=actual_ratio,
        )

    def dechunk(
        self,
        refined_concepts: torch.Tensor,
        packet: ChunkPacket,
        h_tok_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Strictly causal H-Net EMA concept smoothing + straight-through broadcast to tokens."""
        if self.mode == "none":
            return self.res_proj(h_tok_residual) + self.core_to_dec(refined_concepts)

        if self.mode == "fixed_stride":
            d = refined_concepts.shape[-1]
            idx = packet.concept_id_per_tok.unsqueeze(-1).expand(-1, -1, d)
            tok_from_core = torch.gather(refined_concepts, dim=1, index=idx)
            return self.res_proj(h_tok_residual) + self.core_to_dec(tok_from_core)

        _, m_max, d = refined_concepts.shape
        dev_type = refined_concepts.device.type if refined_concepts.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p_f = packet.concept_probs.float().clamp(1e-5, 1.0 - 1e-5)
            p_eff = p_f.clone()
            p_eff[:, 0] = 1.0

            log_1mp = torch.log((1.0 - p_f).clamp_min(1e-6))
            log_1mp[:, 0] = 0.0
            Q = torch.cumsum(log_1mp, dim=1)

            tril = torch.tril(torch.ones((m_max, m_max), device=refined_concepts.device, dtype=torch.bool))
            q_diff = Q.unsqueeze(2) - Q.unsqueeze(1)
            W = torch.where(
                tril.unsqueeze(0),
                torch.exp(q_diff.clamp(max=0.0)) * p_eff.unsqueeze(1),
                torch.zeros((), device=refined_concepts.device, dtype=torch.float32),
            )
            c_bar = torch.bmm(W, refined_concepts.float()).to(refined_concepts.dtype)

        idx = packet.concept_id_per_tok.unsqueeze(-1).expand(-1, -1, d)
        tok_from_core = torch.gather(c_bar, dim=1, index=idx)

        b_f = packet.boundaries.to(packet.token_probs.dtype)
        conf = b_f * packet.token_probs + (1.0 - b_f) * (1.0 - packet.token_probs)
        ste_conf = (1.0 + (conf - conf.detach())).unsqueeze(-1)

        return self.res_proj(h_tok_residual) + self.core_to_dec(tok_from_core) * ste_conf
