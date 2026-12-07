"""Pillar 1: Hardware-Matched Multi-Timescale Memory Continuum.

Implements three physically distinct memory substrates matched to timescale:
    1. EngramMemory (Timescale infinity): DeepSeek-style O(1) multi-head hashed
       causal bigram/trigram lookup table with contextual sigmoid gating.
    2. KDALinearAttention (Timescale ms): Kimi Delta Attention (channel-wise
       gated DeltaNet) with an exact overflow-free chunkwise-parallel WY solver
       + step-by-step recurrent reference for unit-test verification.
    3. ULaCETMemoryPool (Timescale sec-min): Globally shared fast-weight SwiGLU
       expert pool (uTTT-MoE) updated at large concept chunks via 5-step Muon
       Newton-Schulz orthogonalization (LaCT) on Semantic Predictive Gaps e_t
       (GAP-TTT) with a diagonal Fisher-weighted elastic anchor (ETTT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from continuum4.mhc import RMSNorm


# ===========================================================================
# 1. DeepSeek Engram: O(1) Causal Hashed Conditional Memory
# ===========================================================================

class EngramMemory(nn.Module):
    """Deterministic O(1) causal N-gram lookup memory (DeepSeek Engram, arXiv:2601.07372).

    Hashes causal (x_{t-1}, x_t) bigrams and (x_{t-2}, x_{t-1}, x_t) trigrams across
    multiple independent prime hash heads, projects retrieved static knowledge, and
    fuses it into hidden states via a context-aware sigmoid gate.
    """

    def __init__(
        self,
        d_tok: int,
        table_size: int = 32768,
        d_emb: int = 64,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.d_tok = d_tok
        self.table_size = table_size
        self.d_emb = d_emb
        self.n_heads = n_heads

        # Independent hash tables per head (offloadable to CPU RAM at large scale)
        self.tables = nn.ModuleList(
            [nn.Embedding(table_size, d_emb) for _ in range(n_heads)]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, std=0.02)

        # Distinct large odd multipliers per head for collision-resistant multiplicative hashing
        primes_a = [2654435761, 2246822519, 3266489917, 668265263, 374761393, 1597334677]
        primes_b = [1402946737, 1609587929, 965002927, 2870177453, 2971215073, 198491317]
        primes_c = [1013904223, 1664525, 214013, 1103515245, 48271, 69621]
        self.register_buffer("ha", torch.tensor(primes_a[:n_heads], dtype=torch.long), persistent=False)
        self.register_buffer("hb", torch.tensor(primes_b[:n_heads], dtype=torch.long), persistent=False)
        self.register_buffer("hc", torch.tensor(primes_c[:n_heads], dtype=torch.long), persistent=False)

        in_dim = n_heads * d_emb
        self.val_proj = nn.Linear(in_dim, d_tok, bias=False)
        self.key_proj = nn.Linear(in_dim, d_tok, bias=False)
        self.norm_h = RMSNorm(d_tok)
        self.norm_k = RMSNorm(d_tok)
        # Depthwise causal conv over retrieved values (kernel=3) for local smoothing
        self.local_conv = nn.Conv1d(d_tok, d_tok, kernel_size=3, padding=0, groups=d_tok, bias=False)
        nn.init.zeros_(self.val_proj.weight)  # Smooth residual startup

    def _causal_hash_indices(self, token_ids: torch.Tensor) -> list[torch.Tensor]:
        """Compute strictly causal bigram (first half heads) & trigram (second half) hashes."""
        b, t = token_ids.shape
        x0 = token_ids.long()
        pad1 = torch.zeros((b, 1), device=token_ids.device, dtype=torch.long)
        x1 = torch.cat([pad1, x0[:, :-1]], dim=1)
        x2 = torch.cat([pad1, x1[:, :-1]], dim=1)

        indices = []
        half = max(self.n_heads // 2, 1)
        for h in range(self.n_heads):
            if h < half:
                raw = x0 * self.ha[h] ^ (x1 * self.hb[h])
            else:
                raw = (x0 * self.ha[h]) ^ (x1 * self.hb[h]) ^ (x2 * self.hc[h])
            idx = torch.remainder(raw.abs(), self.table_size)
            indices.append(idx)
        return indices

    def forward(self, token_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Retrieve static N-gram memory and fuse via contextual gating."""
        indices = self._causal_hash_indices(token_ids)
        embs = [tbl(idx) for tbl, idx in zip(self.tables, indices)]
        e = torch.cat(embs, dim=-1).to(h.dtype)  # (B, T, n_heads * d_emb)

        k = self.norm_k(self.key_proj(e))
        q = self.norm_h(h)
        # Contextual dot-product gate in (0, 1)
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / (self.d_tok ** 0.5))

        v = self.val_proj(e) * gate
        # Strictly causal left-padded depthwise conv
        v_conv = F.pad(v.transpose(1, 2), (2, 0))
        v = v + F.silu(self.local_conv(v_conv).transpose(1, 2))
        return h + v


# ===========================================================================
# 2. Kimi Delta Attention (KDA): Exact Overflow-Free Chunkwise-Parallel Solver
# ===========================================================================

def _solve_unit_lower_triangular(L: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve (I + A) X = rhs where L = I + A is unit lower triangular (..., C, C).

    Uses native `torch.linalg.solve_triangular` on CPU/CUDA and an exact forward
    substitution fallback on MPS where solve_triangular may not be supported.
    """
    if L.device.type != "mps":
        return torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    # Exact forward substitution for small chunk size C (e.g., 16-64) on MPS
    c = L.shape[-1]
    xs = []
    for i in range(c):
        if i == 0:
            xi = rhs[..., 0, :]
        else:
            prev = torch.stack(xs, dim=-2)  # (..., i, Dv)
            contrib = torch.einsum("...j,...jd->...d", L[..., i, :i], prev)
            xi = rhs[..., i, :] - contrib
        xs.append(xi)
    return torch.stack(xs, dim=-2)


def kda_recurrent_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step reference implementation of channel-wise Gated DeltaNet (KDA).

    Shapes:
        q, k:      (B, H, T, Dk)   (k is L2-normalized along Dk)
        v:         (B, H, T, Dv)
        log_alpha: (B, H, T, Dk)   (<= 0, channel-wise log forget gate)
        beta:      (B, H, T)       (in (0, 1), step learning rate)
    """
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros((b, h, dk, dv), device=q.device, dtype=torch.float32)
    )
    alpha = torch.exp(log_alpha.float())
    qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()

    outs = []
    for step in range(t):
        S = alpha[:, :, step, :].unsqueeze(-1) * S
        k_t = kf[:, :, step, :]  # (B, H, Dk)
        v_t = vf[:, :, step, :]  # (B, H, Dv)
        b_t = bf[:, :, step].unsqueeze(-1)  # (B, H, 1)
        v_hat = torch.einsum("bhkd,bhk->bhd", S, k_t)
        u_t = b_t * (v_t - v_hat)
        S = S + torch.einsum("bhk,bhd->bhkd", k_t, u_t)
        o_t = torch.einsum("bhkd,bhk->bhd", S, qf[:, :, step, :])
        outs.append(o_t)

    return torch.stack(outs, dim=2).to(q.dtype), S.to(q.dtype)


def _kda_chunk_exact_5d(
    qc: torch.Tensor,
    kc: torch.Tensor,
    gc: torch.Tensor,
    bc: torch.Tensor,
    tril_incl: torch.Tensor,
    tril_strict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fallback exact 5D kernel used only when a chunk has extreme decay range (>= 8.0)."""
    chunk_size = qc.shape[2]
    g_diff = gc.unsqueeze(3) - gc.unsqueeze(2)
    decay_incl = torch.where(
        tril_incl.view(1, 1, chunk_size, chunk_size, 1),
        torch.exp(g_diff.clamp(max=0.0)),
        torch.zeros((), device=qc.device, dtype=torch.float32),
    )
    decay_strict = decay_incl * tril_strict.view(1, 1, chunk_size, chunk_size, 1)
    A = torch.einsum("bhid,bhjd,bhijd->bhij", kc, kc, decay_strict) * bc.unsqueeze(-1)
    L_qk = torch.einsum("bhid,bhjd,bhijd->bhij", qc, kc, decay_incl)
    return A, L_qk


def kda_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    init_state: Optional[torch.Tensor] = None,
    fast_path_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched WY chunkwise-parallel solver for KDA (channel-wise Gated DeltaNet).

    Precomputes ALL chunk-independent matrices (A, L_qk, k_hat, q_hat, end_decay) and
    executes ONE single batched `solve_triangular` across all chunks (B, H, N, C, C)
    outside the sequential state-carry loop (~12x fewer CUDA kernel launches!).

    When `fast_path_only=True` (guaranteed chunk span <= 8.0, as in KDALinearAttention),
    executes with ZERO GPU->CPU synchronization stalls. Otherwise checks max span and
    uses the checkpointed exact 5D fallback for extreme decays.
    """
    dev_type = q.device.type if q.device.type in ("cuda", "cpu") else "cpu"
    orig_dtype = q.dtype
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        b, h, t, dk = q.shape
        dv = v.shape[-1]

        pad = (chunk_size - (t % chunk_size)) % chunk_size
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, 0, 0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)

        t_pad = q.shape[2]
        n_chunks = t_pad // chunk_size

        qf = q.float().view(b, h, n_chunks, chunk_size, dk)
        kf = k.float().view(b, h, n_chunks, chunk_size, dk)
        vf = v.float().view(b, h, n_chunks, chunk_size, dv)
        laf = log_alpha.float().view(b, h, n_chunks, chunk_size, dk)
        bf = beta.float().view(b, h, n_chunks, chunk_size)

        # Cumulative log-decay inside each chunk: 0 >= g_0 >= ... >= g_{C-1}
        g = torch.cumsum(laf, dim=3)  # (B, H, N, C, Dk)

        tril_strict = torch.tril(
            torch.ones((chunk_size, chunk_size), device=q.device, dtype=torch.bool), diagonal=-1
        )
        tril_incl = torch.tril(
            torch.ones((chunk_size, chunk_size), device=q.device, dtype=torch.bool), diagonal=0
        )
        eye_c = torch.eye(chunk_size, device=q.device, dtype=torch.float32)

        use_fast_4d = fast_path_only or (
            float((g[:, :, :, 0, :] - g[:, :, :, -1, :]).detach().max().item()) < 8.5
        )

        # --- 1. Batched intra-chunk A & L_qk across ALL N chunks simultaneously ---
        if use_fast_4d:
            g_mid = 0.5 * (g[:, :, :, :1, :] + g[:, :, :, -1:, :])
            pos_scale = torch.exp((g - g_mid).clamp(-6.0, 6.0))
            neg_scale = torch.exp((g_mid - g).clamp(-6.0, 6.0))
            k_pos = kf * pos_scale
            k_neg = kf * neg_scale
            q_pos = qf * pos_scale

            A = torch.matmul(k_pos, k_neg.transpose(-1, -2)).masked_fill(~tril_strict, 0.0) * bf.unsqueeze(-1)
            L_qk = torch.matmul(q_pos, k_neg.transpose(-1, -2)).masked_fill(~tril_incl, 0.0)
        else:
            A_list, L_list = [], []
            for c_idx in range(n_chunks):
                qc, kc, gc, bc = qf[:, :, c_idx], kf[:, :, c_idx], g[:, :, c_idx], bf[:, :, c_idx]
                if gc.requires_grad or kc.requires_grad or qc.requires_grad:
                    ac, lc = torch.utils.checkpoint.checkpoint(
                        _kda_chunk_exact_5d, qc, kc, gc, bc, tril_incl, tril_strict, use_reentrant=False
                    )
                else:
                    ac, lc = _kda_chunk_exact_5d(qc, kc, gc, bc, tril_incl, tril_strict)
                A_list.append(ac)
                L_list.append(lc)
            A = torch.stack(A_list, dim=2)
            L_qk = torch.stack(L_list, dim=2)

        # --- 2. Batched state scaling & SINGLE batched WY triangular solve ---
        exp_g = torch.exp(g.clamp(max=0.0))
        k_hat = kf * exp_g   # (B, H, N, C, Dk)
        q_hat = qf * exp_g   # (B, H, N, C, Dk)

        bf_exp = bf.unsqueeze(-1)
        rhs_cat = torch.cat([bf_exp * vf, bf_exp * k_hat], dim=-1)  # (B, H, N, C, Dv + Dk)
        sol = _solve_unit_lower_triangular(eye_c + A, rhs_cat)
        u_base = sol[..., :dv]  # (B, H, N, C, Dv)
        w_mat = sol[..., dv:]   # (B, H, N, C, Dk)

        g_last = g[:, :, :, -1:, :]  # (B, H, N, 1, Dk)
        k_end = kf * torch.exp((g_last - g).clamp(max=0.0))  # (B, H, N, C, Dk)
        state_decay = torch.exp(g_last.squeeze(3).clamp(max=0.0)).unsqueeze(-1)  # (B, H, N, Dk, 1)

        # --- 3. Single minimal sequential inter-chunk state carry (ONLY 3 tiny matmuls/chunk!) ---
        S = (
            init_state.float().clone()
            if init_state is not None
            else torch.zeros((b, h, dk, dv), device=q.device, dtype=torch.float32)
        )
        u_chunks = []
        inter_chunks = []
        for c_idx in range(n_chunks):
            uc = u_base[:, :, c_idx] - torch.matmul(w_mat[:, :, c_idx], S)
            inter_chunks.append(torch.matmul(q_hat[:, :, c_idx], S))
            u_chunks.append(uc)
            S = state_decay[:, :, c_idx] * S + torch.matmul(k_end[:, :, c_idx].transpose(-1, -2), uc)

        U_all = torch.stack(u_chunks, dim=2)    # (B, H, N, C, Dv)
        intra_out = torch.matmul(L_qk, U_all)   # Single batched matmul across ALL N chunks!
        inter_out = torch.stack(inter_chunks, dim=2)
        out = (inter_out + intra_out).reshape(b, h, t_pad, dv)[:, :, :t, :]
        return out.to(orig_dtype), S.to(orig_dtype)


class KDALinearAttention(nn.Module):
    """Kimi Delta Attention (Channel-Wise Gated DeltaNet) layer for Tier 0 & KDA-MoE baselines."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 64) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Channel-wise forget gate (low-rank for parameter efficiency, as in Kimi Linear)
        gate_rank = max(self.d_head, d_model // 4)
        self.alpha_proj = nn.Sequential(
            nn.Linear(d_model, gate_rank, bias=False),
            nn.Linear(gate_rank, d_model, bias=True),
        )
        # Initialize forget bias positive so initial decay alpha ~ 0.90-0.95 (smooth memory)
        nn.init.constant_(self.alpha_proj[1].bias, 2.5)

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -1.0)  # Initial lr beta ~ 0.27

        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = RMSNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Short causal depthwise conv on Q, K, V (standard Mamba2 / DeltaNet local feature mixing)
        self.short_conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=4, padding=0, groups=3 * d_model)

    def forward(
        self,
        x: torch.Tensor,
        init_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        qkv = self.qkv_proj(x)
        # Strictly causal left-padded conv (kernel=4 -> pad left by 3)
        qkv = F.silu(self.short_conv(F.pad(qkv.transpose(1, 2), (3, 0))).transpose(1, 2))
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        # L2-normalize q and k so the rank-1 Householder update (I - beta k k^T) is strictly contractive
        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        # Channel-wise log forget gate <= 0; lower-bound guarantees chunk span <= 8.0
        # so batched fast 4D WY path runs with ZERO GPU->CPU sync stalls (delta rule still
        # handles exact per-key single-token erasure via beta!).
        min_log_alpha = -8.0 / max(float(self.chunk_size), 1.0)
        log_alpha = (
            F.logsigmoid(self.alpha_proj(x).float())
            .clamp(min=min_log_alpha)
            .view(b, t, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)  # (B, H, T)

        o, final_state = kda_chunkwise(
            q, k, v, log_alpha, beta, chunk_size=self.chunk_size, init_state=init_state, fast_path_only=True
        )
        o = self.out_norm(o)
        o = o.transpose(1, 2).contiguous().view(b, t, d)
        o = o * F.silu(self.out_gate(x))
        return self.out_proj(o), final_state


# ===========================================================================
# 3. uLaCET-MoE: Globally Shared Fast-Weight Memory Pool (Muon + Elastic + GAP)
# ===========================================================================

def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Muon / LaCT inner-loop update).

    Maps arbitrary batched gradient matrix G (..., M, N) toward the nearest semi-orthogonal
    matrix U V^T, bounding singular values near 1 and eliminating fast-weight gradient blowup.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    dev_type = G.device.type if G.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        X = G.float()
        transposed = False
        if X.shape[-2] > X.shape[-1]:
            X = X.transpose(-2, -1)
            transposed = True

        norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
        X = X / norm

        for _ in range(steps):
            A = torch.matmul(X, X.transpose(-2, -1))
            B = b * A + c * torch.matmul(A, A)
            X = a * X + torch.matmul(B, X)

        if transposed:
            X = X.transpose(-2, -1)
        return X.to(orig_dtype)


@dataclass
class ULaCETState:
    """Per-sequence globally shared fast-weight state (shared across ALL core layers & loops)."""

    w_up: torch.Tensor       # (B, E, D, R)
    w_gate: torch.Tensor     # (B, E, D, R)
    w_down: torch.Tensor     # (B, E, R, D)
    anchor_up: torch.Tensor
    anchor_gate: torch.Tensor
    anchor_down: torch.Tensor
    fisher_up: torch.Tensor
    fisher_gate: torch.Tensor
    fisher_down: torch.Tensor

    def bytes_per_sequence(self) -> int:
        b = self.w_up.shape[0]
        total_bytes = 0
        for t in (
            self.w_up, self.w_gate, self.w_down,
            self.anchor_up, self.anchor_gate, self.anchor_down,
            self.fisher_up, self.fisher_gate, self.fisher_down,
        ):
            total_bytes += t.numel() * t.element_size()
        return total_bytes // max(b, 1)


class ULaCETMemoryPool(nn.Module):
    """Globally Shared Elastic Large-Chunk Test-Time Training Memory Pool (uLaCET-MoE).

    Unifies four 2025-2026 breakthroughs:
        - uTTT-MoE (arXiv:2610.05484): One fast-weight expert pool shared across BOTH
          time and depth, cutting per-sequence HBM by a factor of L (layer count).
        - LaCT (Test-Time Training Done Right): Large-chunk updates with 5-step Muon
          Newton-Schulz orthogonalization -> compute-bound GEMMs & bounded singular values.
        - ETTT / LaCET (arXiv:2604.07350): Diagonal Fisher-weighted elastic prior
          anchored to EMA fast weights -> eliminates multi-chunk catastrophic forgetting.
        - GAP-TTT (2026): Writes ONLY the unexplained Semantic Predictive Gap e_t
          weighted by surprise -> avoids wasting fast-weight capacity on static priors.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        rank: int = 48,
        muon_steps: int = 5,
        init_lr: float = 0.08,
        elastic_weight: float = 0.05,
        fisher_ema: float = 0.90,
        anchor_ema: float = 0.90,
        bias_lr: float = 0.005,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.rank = rank
        self.muon_steps = muon_steps
        self.fisher_ema = fisher_ema
        self.anchor_ema = anchor_ema
        self.bias_lr = bias_lr

        # Meta-learned initial fast weights W_0 shared globally across all layers & loops
        scale = (1.0 / d_model) ** 0.5
        self.w_up_0 = nn.Parameter(torch.randn(n_experts, d_model, rank) * scale)
        self.w_gate_0 = nn.Parameter(torch.randn(n_experts, d_model, rank) * scale)
        self.w_down_0 = nn.Parameter(torch.randn(n_experts, rank, d_model) * (scale * 0.25))

        # Learned projections for memory query, write key, and value target alignment
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.out_norm = RMSNorm(d_model)

        # Learned per-expert inner step-size & elastic strength (positive via softplus)
        self.log_lr = nn.Parameter(torch.full((n_experts,), float(torch.tensor(init_lr).expm1().clamp_min(1e-4).log())))
        self.log_elastic = nn.Parameter(
            torch.full((n_experts,), float(torch.tensor(elastic_weight).expm1().clamp_min(1e-4).log()))
        )

        # Aux-loss-free router into the globally shared fast-weight pool (on-device accumulators!)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("_last_load_frac", torch.full((n_experts,), 1.0 / n_experts))
        self.register_buffer("_pending_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_pending_total", torch.zeros((), dtype=torch.float32), persistent=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> ULaCETState:
        """Initialize per-sequence globally shared fast weights from learned meta-prior W_0."""
        w_up = self.w_up_0.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        w_gate = self.w_gate_0.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        w_down = self.w_down_0.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        return ULaCETState(
            w_up=w_up,
            w_gate=w_gate,
            w_down=w_down,
            anchor_up=w_up.detach().clone(),
            anchor_gate=w_gate.detach().clone(),
            anchor_down=w_down.detach().clone(),
            fisher_up=torch.zeros_like(w_up),
            fisher_gate=torch.zeros_like(w_gate),
            fisher_down=torch.zeros_like(w_down),
        )

    def _route(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return sparse routing weight tensor (B, C, E) with only top_k non-zero entries."""
        raw_scores = torch.sigmoid(self.router(x).float())  # (B, C, E)
        biased = raw_scores + self.expert_bias.view(1, 1, -1)
        _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1)  # (B, C, K)
        topk_raw = torch.gather(raw_scores, dim=-1, index=topk_idx)
        topk_w = topk_raw / topk_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if self.training:
            with torch.no_grad():
                flat_idx = topk_idx.reshape(-1)
                if valid_mask is not None:
                    src = valid_mask.float().unsqueeze(-1).expand_as(topk_idx).reshape(-1)
                    total = src.sum()
                else:
                    src = torch.ones_like(flat_idx, dtype=torch.float32)
                    total = float(flat_idx.numel())
                self._pending_counts.scatter_add_(0, flat_idx, src)
                self._pending_total.add_(total)

        # Scatter into dense (B, C, E) sparse mask for clean batched einsums over small E (4-16)
        weights = torch.zeros_like(raw_scores)
        weights.scatter_(-1, topk_idx, topk_w)
        if valid_mask is not None:
            weights = weights * valid_mask.unsqueeze(-1).float()
        return weights.to(x.dtype), topk_idx

    def read(
        self,
        x: torch.Tensor,
        state: ULaCETState,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Read from per-sequence globally shared fast-weight experts for a chunk of concepts (B, C, D)."""
        q = self.q_norm(self.q_proj(x))  # (B, C, D)
        route_w, _ = self._route(q, valid_mask=valid_mask)  # (B, C, E)

        # Batched low-rank SwiGLU across experts:
        # h_up, h_gate: (B, E, C, R)
        h_up = torch.einsum("bcd,bedr->becr", q, state.w_up)
        h_gate = torch.einsum("bcd,bedr->becr", q, state.w_gate)
        act = F.silu(h_gate) * h_up
        exp_out = torch.einsum("becr,berd->becd", act, state.w_down)  # (B, E, C, D)

        # Combine routed fast-weight outputs
        out = torch.einsum("bce,becd->bcd", route_w, exp_out)
        out = self.out_proj(self.out_norm(out))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out

    def update_chunk(
        self,
        keys_x: torch.Tensor,
        gap_targets: torch.Tensor,
        surprise_weights: torch.Tensor,
        state: ULaCETState,
        valid_mask: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[ULaCETState, Dict[str, float]]:
        """Large-chunk Muon-orthogonalized Elastic update on Semantic Predictive Gaps e_t.

        Computes exact analytic gradients of the routed SwiGLU MSE gap loss in pure
        batched matmuls (zero nested create_graph autograd issues, 100% differentiable
        back to meta-init W_0, projections, and inner step-sizes).
        """
        k = self.k_norm(self.k_proj(keys_x))           # (B, C, D)
        v_target = self.v_proj(gap_targets)            # (B, C, D)
        route_w, _ = self._route(k, valid_mask=valid_mask)  # (B, C, E)

        # Weight each concept's write contribution by smooth surprise gate & routing affinity
        sw = surprise_weights.clamp(0.0, 4.0).unsqueeze(-1)  # (B, C, 1)
        if valid_mask is not None:
            sw = sw * valid_mask.unsqueeze(-1).to(sw.dtype)
        eff_w = (route_w * sw).transpose(1, 2)  # (B, E, C)
        denom = eff_w.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, E, 1)

        # Forward through current fast-weight experts
        h_up = torch.einsum("bcd,bedr->becr", k, state.w_up)       # (B, E, C, R)
        h_gate = torch.einsum("bcd,bedr->becr", k, state.w_gate)   # (B, E, C, R)
        sig_g = torch.sigmoid(h_gate)
        silu_g = h_gate * sig_g
        silu_grad = sig_g * (1.0 + h_gate * (1.0 - sig_g))
        act = silu_g * h_up                                        # (B, E, C, R)
        pred = torch.einsum("becr,berd->becd", act, state.w_down)  # (B, E, C, D)

        # Weighted residual R = eff_w / denom * (pred - v_target)
        residual = (pred - v_target.unsqueeze(1)) * (eff_w / denom).unsqueeze(-1)  # (B, E, C, D)

        # Exact analytic gradients wrt W_down, W_up, W_gate (compute-bound batched GEMMs!)
        g_down = torch.einsum("becr,becd->berd", act, residual)                  # (B, E, R, D)
        d_act = torch.einsum("becd,berd->becr", residual, state.w_down)          # (B, E, C, R)
        g_up = torch.einsum("bcd,becr->bedr", k, d_act * silu_g)                 # (B, E, D, R)
        g_gate = torch.einsum("bcd,becr->bedr", k, d_act * h_up * silu_grad)     # (B, E, D, R)

        # 5-step Muon Newton-Schulz orthogonalization (LaCT)
        o_up = newton_schulz_5(g_up, steps=self.muon_steps)
        o_gate = newton_schulz_5(g_gate, steps=self.muon_steps)
        o_down = newton_schulz_5(g_down, steps=self.muon_steps)

        # Zero out updates for experts that received no active routed concepts in this chunk
        active_exp = (eff_w.sum(dim=-1) > 1e-6).to(k.dtype).view(k.shape[0], self.n_experts, 1, 1)

        lr = F.softplus(self.log_lr).to(k.dtype).view(1, self.n_experts, 1, 1)
        lam_el = F.softplus(self.log_elastic).to(k.dtype).view(1, self.n_experts, 1, 1)

        # Diagonal Fisher-weighted Elastic Anchor pull (ETTT / LaCET)
        el_up = lam_el * state.fisher_up.detach() * (state.w_up - state.anchor_up.detach())
        el_gate = lam_el * state.fisher_gate.detach() * (state.w_gate - state.anchor_gate.detach())
        el_down = lam_el * state.fisher_down.detach() * (state.w_down - state.anchor_down.detach())

        new_w_up = state.w_up - active_exp * (lr * o_up + el_up)
        new_w_gate = state.w_gate - active_exp * (lr * o_gate + el_gate)
        new_w_down = state.w_down - active_exp * (lr * o_down + el_down)

        # Update detached EMA anchor and diagonal Fisher importance matrix
        with torch.no_grad():
            f_ema = self.fisher_ema
            a_ema = self.anchor_ema
            new_fisher_up = f_ema * state.fisher_up + (1.0 - f_ema) * g_up.detach().square()
            new_fisher_gate = f_ema * state.fisher_gate + (1.0 - f_ema) * g_gate.detach().square()
            new_fisher_down = f_ema * state.fisher_down + (1.0 - f_ema) * g_down.detach().square()

            new_anchor_up = a_ema * state.anchor_up + (1.0 - a_ema) * new_w_up.detach()
            new_anchor_gate = a_ema * state.anchor_gate + (1.0 - a_ema) * new_w_gate.detach()
            new_anchor_down = a_ema * state.anchor_down + (1.0 - a_ema) * new_w_down.detach()

            diag: Dict[str, float] = {}
            if return_diagnostics:
                diag["ulacet_gap_mse"] = float(((pred.detach() - v_target.detach().unsqueeze(1)).square().mean()).item())
                diag["ulacet_delta_norm"] = float((new_w_down.detach() - state.w_down.detach()).norm().item())

        new_state = ULaCETState(
            w_up=new_w_up,
            w_gate=new_w_gate,
            w_down=new_w_down,
            anchor_up=new_anchor_up,
            anchor_gate=new_anchor_gate,
            anchor_down=new_anchor_down,
            fisher_up=new_fisher_up,
            fisher_gate=new_fisher_gate,
            fisher_down=new_fisher_down,
        )
        return new_state, diag

    @torch.no_grad()
    def update_load_balance_biases(self, return_metrics: bool = False) -> Dict[str, float]:
        has_data = self._pending_total > 0.0
        load_frac = self._pending_counts / self._pending_total.clamp_min(1.0)
        target = 1.0 / self.n_experts
        self.expert_bias.add_(self.bias_lr * torch.sign(target - load_frac) * has_data.float())
        self.expert_bias.sub_(self.expert_bias.mean())
        self._last_load_frac.copy_(torch.where(has_data, load_frac, self._last_load_frac))
        self._pending_counts.zero_()
        self._pending_total.zero_()
        if not return_metrics:
            return {}
        lf = self._last_load_frac
        cv = float((lf.std(unbiased=False) / lf.mean().clamp_min(1e-8)).item())
        return {"fast_load_cv": cv}
