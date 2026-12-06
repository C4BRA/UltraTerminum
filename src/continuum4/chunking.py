"""Strictly Causal Dynamic Concept Chunking & De-Chunking (H-Net style).

Reference:
    Hwang, Wang, Gu, "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling" (H-Net, 2025).

Strict Causality Guarantee:
    - Boundary probability p_t at token t depends ONLY on causal encoder states (h_{t-1}, h_t).
    - Selected concept c_tau = proj(h_{t_tau}) carries ONLY information from tokens <= t_tau.
    - De-chunking broadcasts concept tau ONLY to tokens t in [t_tau, t_{tau+1} - 1] (so t_tau <= t).
    - Changing any token at position > t has 0.0 effect on outputs at positions <= t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from continuum4.mhc import RMSNorm


@dataclass
class ChunkPacket:
    """Packed concept representation + metadata needed for strictly causal de-chunking."""

    concepts: torch.Tensor          # (B, M_max, D_model)
    concept_mask: torch.Tensor      # (B, M_max) bool
    concept_probs: torch.Tensor     # (B, M_max) float in [0, 1]
    concept_id_per_tok: torch.Tensor  # (B, T) long in [0, M_max - 1]
    token_probs: torch.Tensor       # (B, T) float boundary probabilities
    boundaries: torch.Tensor        # (B, T) bool
    ratio_loss: torch.Tensor        # scalar H-Net target compression ratio loss
    compression_ratio: float        # actual average tokens / concepts


class DynamicConceptChunker(nn.Module):
    """Causal H-Net boundary router, concept packer, and EMA straight-through de-chunker."""

    def __init__(
        self,
        d_tok: int,
        d_model: int,
        target_ratio: float = 4.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_tok = d_tok
        self.d_model = d_model
        self.target_ratio = max(float(target_ratio), 1.0)
        self.enabled = enabled

        # Boundary cosine-dissimilarity projections (H-Net Eq. 2)
        self.q_router = nn.Linear(d_tok, d_tok, bias=False)
        self.k_router = nn.Linear(d_tok, d_tok, bias=False)
        # Initialize close to identity so initial cosine similarity reflects real token transitions
        nn.init.eye_(self.q_router.weight)
        nn.init.eye_(self.k_router.weight)
        self.boundary_bias = nn.Parameter(torch.zeros(1))

        # Projections between Tier 0 token space and Tier 1 concept space
        # Pre-norm BEFORE linear projection so concepts are free to form a true N(0, I_D) Gaussian under SIGReg!
        self.pre_core_norm = RMSNorm(d_tok)
        self.enc_to_core = nn.Linear(d_tok, d_model, bias=False)
        self.core_to_dec = nn.Linear(d_model, d_tok, bias=False)
        self.res_proj = nn.Linear(d_tok, d_tok, bias=False)

    def chunk(self, h_tok: torch.Tensor) -> ChunkPacket:
        """Compress causal token sequence (B, T, D_tok) into causal concepts (B, M_max, D_model)."""
        b, t, _ = h_tok.shape
        device = h_tok.device

        if not self.enabled or self.target_ratio <= 1.0:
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
                compression_ratio=1.0,
            )

        # Strictly causal cosine dissimilarity between q(h_t) and k(h_{t-1})
        q = F.normalize(self.q_router(h_tok).float(), p=2, dim=-1)
        k = F.normalize(self.k_router(h_tok).float(), p=2, dim=-1)

        if t > 1:
            cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)  # (B, T-1)
            p_rest = torch.clamp(0.5 * (1.0 - cos_sim) + self.boundary_bias, min=1e-4, max=1.0 - 1e-4)
            p_first = torch.ones((b, 1), device=device, dtype=torch.float32)
            p = torch.cat([p_first, p_rest], dim=1)  # (B, T)
        else:
            p = torch.ones((b, 1), device=device, dtype=torch.float32)

        # Hard boundary decisions (position 0 is always a boundary so every token has a causal concept)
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
        m_max = int(counts.max().item())

        # Project all token states and scatter/gather selected boundary positions into (B, M_max, D_model)
        h_core_all = self.enc_to_core(self.pre_core_norm(h_tok))  # (B, T, D_model)
        concepts = h_core_all.new_zeros((b, m_max, self.d_model))
        concept_mask = torch.zeros((b, m_max), device=device, dtype=torch.bool)
        concept_probs = p.new_zeros((b, m_max))

        # Vectorized scatter per batch item (B is small, e.g., 4-64 -> microseconds)
        for bi in range(b):
            pos = torch.nonzero(boundaries[bi], as_tuple=False).squeeze(-1)
            m_i = pos.numel()
            concepts[bi, :m_i] = h_core_all[bi, pos]
            concept_mask[bi, :m_i] = True
            concept_probs[bi, :m_i] = p[bi, pos]

        actual_ratio = float((b * t) / max(int(counts.sum().item()), 1))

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
        if not self.enabled or self.target_ratio <= 1.0:
            return self.res_proj(h_tok_residual) + self.core_to_dec(refined_concepts)

        b, m_max, d = refined_concepts.shape
        # 1. Exact vectorized causal EMA smoothing along concept axis (zero overflow):
        #    c_bar_tau = p_tau * c_tilde_tau + (1 - p_tau) * c_bar_{tau - 1}
        #    => c_bar_tau = sum_{j<=tau} exp(Q_tau - Q_j) * p_j * c_tilde_j, where Q_tau = sum_{r=1}^tau log(1 - p_r) <= 0
        dev_type = refined_concepts.device.type if refined_concepts.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p_f = packet.concept_probs.float().clamp(1e-5, 1.0 - 1e-5)  # (B, M_max)
            p_eff = p_f.clone()
            p_eff[:, 0] = 1.0  # First concept always starts clean

            log_1mp = torch.log((1.0 - p_f).clamp_min(1e-6))
            log_1mp[:, 0] = 0.0
            Q = torch.cumsum(log_1mp, dim=1)  # (B, M_max), strictly <= 0

            tril = torch.tril(torch.ones((m_max, m_max), device=refined_concepts.device, dtype=torch.bool))
            q_diff = Q.unsqueeze(2) - Q.unsqueeze(1)  # Q_tau - Q_j <= 0 for j <= tau
            W = torch.where(
                tril.unsqueeze(0),
                torch.exp(q_diff.clamp(max=0.0)) * p_eff.unsqueeze(1),
                torch.zeros((), device=refined_concepts.device, dtype=torch.float32),
            )
            c_bar = torch.bmm(W, refined_concepts.float()).to(refined_concepts.dtype)  # (B, M_max, D_model)

        # 2. Causal broadcast: each token t reads ONLY concept_id[b, t] (boundary <= t)
        idx = packet.concept_id_per_tok.unsqueeze(-1).expand(-1, -1, d)  # (B, T, D_model)
        tok_from_core = torch.gather(c_bar, dim=1, index=idx)  # (B, T, D_model)

        # 3. Straight-through confidence scaling (routes gradients cleanly into router probs p_t)
        b_f = packet.boundaries.to(packet.token_probs.dtype)
        conf = b_f * packet.token_probs + (1.0 - b_f) * (1.0 - packet.token_probs)
        ste_conf = (1.0 + (conf - conf.detach())).unsqueeze(-1)  # Forward = 1.0, backward = d(conf)

        out = self.res_proj(h_tok_residual) + self.core_to_dec(tok_from_core) * ste_conf
        return out
