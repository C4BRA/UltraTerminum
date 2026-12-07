"""Datasets for Continuum-4 Viability Experiments (Real Text + Multi-Hop Reasoning + Multi-Chunk RULER).

Includes:
    1. RealTextBatcher: Streams FineWeb-Edu or TinyStories via HuggingFace `datasets`
       with GPT-2 tiktoken BPE tokenization (and local deterministic fallback for offline CI).
    2. MultiHopReasoningGenerator: Variable-hop associative chain & state-tracking tasks
       specifically designed to test Pillar 2 (latent depth recursion vs 1-step lookup).
    3. MultiChunkRulerGenerator: Controlled multi-key Needle-in-a-Haystack across
       configurable chunk distances (testing the Pillar 1 chunk-seam recall boundary!).
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch


class SyntheticStructuredTextBatcher:
    """Offline fallback batcher generating learnable hierarchical token sequences (zero network)."""

    def __init__(self, vocab_size: int = 256, seq_len: int = 128, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        # Learnable grammar motifs + periodic state transitions
        self.n_motifs = 32
        self.motifs = self.rng.integers(4, vocab_size - 4, size=(self.n_motifs, 6))

    def reset_rng(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = np.zeros((batch_size, self.seq_len + 1), dtype=np.int64)
        for b in range(batch_size):
            pos = 0
            cur_motif = int(self.rng.integers(0, self.n_motifs))
            while pos < self.seq_len + 1:
                m = self.motifs[cur_motif]
                take = min(len(m), self.seq_len + 1 - pos)
                seq[b, pos : pos + take] = m[:take]
                pos += take
                # Smooth Markov transition with occasional surprise jump
                if self.rng.random() < 0.8:
                    cur_motif = (cur_motif + 1) % self.n_motifs
                else:
                    cur_motif = int(self.rng.integers(0, self.n_motifs))
        t = torch.from_numpy(seq).to(device)
        return t[:, :-1], t[:, 1:]


class RealTextBatcher:
    """Streaming GPT-2 BPE token batcher backed by HuggingFace `datasets` (TinyStories / FineWeb-Edu)."""

    def __init__(
        self,
        dataset_name: str = "roneneldan/TinyStories",
        dataset_config: Optional[str] = None,
        split: str = "train",
        seq_len: int = 512,
        seed: int = 42,
        max_cached_tokens: int = 25_000_000,
        byte_mode: bool = False,
    ) -> None:
        from datasets import load_dataset

        self.seq_len = seq_len
        self.byte_mode = byte_mode
        if not byte_mode:
            import tiktoken
            self.enc = tiktoken.get_encoding("gpt2")
            self.eot = self.enc.eot_token
        else:
            self.enc = None
            self.eot = 0

        kwargs = {"split": split, "streaming": True}
        if dataset_config is not None:
            ds = load_dataset(dataset_name, dataset_config, **kwargs)
        else:
            ds = load_dataset(dataset_name, **kwargs)

        if split == "train":
            ds = ds.shuffle(seed=seed, buffer_size=2048)

        # Store as compact int32 (half RAM of int64: 25M tokens = 100 MB!)
        chunks: List[np.ndarray] = []
        total = 0
        for row in ds:
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            if byte_mode:
                arr = np.frombuffer(text.encode("utf-8", errors="ignore"), dtype=np.uint8).astype(np.int32)
            else:
                arr = np.asarray(self.enc.encode_ordinary(text) + [self.eot], dtype=np.int32)
            chunks.append(arr)
            total += arr.size
            if total >= max_cached_tokens:
                break

        if total < seq_len + 2:
            raise RuntimeError(f"Loaded too few tokens ({total}) from {dataset_name}")

        self.data = np.concatenate(chunks)[:max_cached_tokens]
        self._init_windows(seed)

    def _init_windows(self, seed: int) -> None:
        """Build shuffled non-overlapping seq_len-stride windows (0% repeat inside epoch 1!)."""
        self._offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        self._n_win = max((len(self.data) - 1) // self.seq_len, 1)
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self._n_win)
        self._cursor = 0
        self.windows_consumed = 0

    def reset_rng(self, seed: int) -> None:
        """Reset permutation order deterministically so every arm sees identical disjoint spans."""
        self._init_windows(seed)

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        idx_parts: List[np.ndarray] = []
        need = batch_size
        while need > 0:
            avail = self._n_win - self._cursor
            if avail <= 0:
                self._order = self.rng.permutation(self._n_win)
                self._cursor = 0
                avail = self._n_win
            take = min(need, avail)
            idx_parts.append(self._order[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        win_ids = idx_parts[0] if len(idx_parts) == 1 else np.concatenate(idx_parts)
        self.windows_consumed += int(win_ids.size)
        starts = win_ids * self.seq_len
        batch = self.data[starts[:, None] + self._offsets]
        t = torch.from_numpy(batch).to(device=device, dtype=torch.long)
        return t[:, :-1], t[:, 1:]


def make_text_batchers(
    dataset: str = "tinystories",
    seq_len: int = 512,
    vocab_size: int = 50257,
    train_tokens: int = 25_000_000,
    val_tokens: int = 500_000,
    seed: int = 42,
    byte_mode: bool = False,
):
    """Build (train_batcher, val_batcher) with 25M-token single-pass buffer (no epoch overfitting)."""
    if dataset == "synthetic":
        return (
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed),
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed + 999),
        )
    if dataset == "tinystories":
        train_b = RealTextBatcher(
            "roneneldan/TinyStories", split="train", seq_len=seq_len, seed=seed,
            max_cached_tokens=train_tokens, byte_mode=byte_mode,
        )
        val_b = RealTextBatcher(
            "roneneldan/TinyStories", split="validation", seq_len=seq_len, seed=seed + 1,
            max_cached_tokens=val_tokens, byte_mode=byte_mode,
        )
        return train_b, val_b
    if dataset == "fineweb_edu":
        full = RealTextBatcher(
            "HuggingFaceFW/fineweb-edu",
            dataset_config="sample-10BT",
            split="train",
            seq_len=seq_len,
            seed=seed,
            max_cached_tokens=train_tokens + val_tokens,
            byte_mode=byte_mode,
        )
        split_idx = len(full.data) - val_tokens
        val_b = object.__new__(RealTextBatcher)
        val_b.seq_len = seq_len
        val_b.byte_mode = byte_mode
        val_b.data = full.data[split_idx:].copy()
        val_b._init_windows(seed + 777)
        full.data = full.data[:split_idx].copy()
        full._init_windows(seed)
        return full, val_b
    raise ValueError(f"Unknown dataset: {dataset}")


# ===========================================================================
# Experiment 2: Multi-Hop Pointer-Chasing & Associative State Tracking
# ===========================================================================

class MultiHopReasoningGenerator:
    """Dense multi-query variable-hop pointer-chasing reasoning task (1-hop to 4-hop).

    Format per sequence (pure token IDs inside [0, vocab_size)):
        [EDGE u1 v1] ... [EDGE uN vN] [NOISE...] [QUERY s1 h1 ANS a1] ... [QUERY sQ hQ ANS aQ]

    Includes Q=12 queries per sequence balanced across 1..max_hops so every batch
    delivers dense, high-SNR reasoning supervision across every hop depth.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        seq_len: int = 128,
        n_nodes: int = 16,
        n_queries: int = 12,
        min_hops: int = 1,
        max_hops: int = 4,
        seed: int = 101,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_nodes = min(n_nodes, vocab_size - 32)
        self.n_queries = n_queries
        self.min_hops = min_hops
        self.max_hops = max_hops
        self.rng = np.random.default_rng(seed)

        self.TOK_PAD = 0
        self.TOK_EDGE = 1
        self.TOK_QUERY = 2
        self.TOK_ANS = 3
        self.TOK_NOISE_START = 4
        self.TOK_HOP_START = 16   # Hop count tokens in [16, 24)
        self.TOK_NODE_START = 32  # Nodes live in [32, 32 + n_nodes)

    def next_batch(
        self,
        batch_size: int,
        device: torch.device,
        fixed_hops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (input_ids, targets, query_ans_positions (B, Q), query_hops (B, Q))."""
        q_count = self.n_queries
        x = np.full((batch_size, self.seq_len), self.TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        ans_pos = np.zeros((batch_size, q_count), dtype=np.int64)
        q_hops = np.zeros((batch_size, q_count), dtype=np.int64)

        hop_choices = list(range(self.min_hops, self.max_hops + 1))
        for b in range(batch_size):
            # Random permutation cycle guaranteeing exact unique out-degree 1 for every node
            perm = self.rng.permutation(self.n_nodes)
            edges = [(int(perm[i]), int(perm[(i + 1) % self.n_nodes])) for i in range(self.n_nodes)]
            self.rng.shuffle(edges)
            adj = dict(edges)

            stream: List[int] = []
            for u, v in edges:
                stream.extend([self.TOK_EDGE, self.TOK_NODE_START + u, self.TOK_NODE_START + v])

            # Fit exact Q queries (5 tokens each: QUERY start hops ANS target)
            query_block_len = q_count * 5
            n_noise = max(0, self.seq_len - query_block_len - len(stream))
            if n_noise > 0:
                stream.extend(self.rng.integers(self.TOK_NOISE_START, self.TOK_HOP_START, size=n_noise).tolist())

            for qi in range(q_count):
                hops = fixed_hops if fixed_hops is not None else hop_choices[qi % len(hop_choices)]
                start_node = int(self.rng.integers(0, self.n_nodes))
                cur = start_node
                for _ in range(hops):
                    cur = adj[cur]
                target_node = cur

                base = len(stream)
                if base + 5 > self.seq_len:
                    break
                stream.extend([
                    self.TOK_QUERY,
                    self.TOK_NODE_START + start_node,
                    self.TOK_HOP_START + hops,
                    self.TOK_ANS,
                    self.TOK_NODE_START + target_node,
                ])
                pos_ans_tok = base + 3  # TOK_ANS predicts target_node at base + 4
                y[b, pos_ans_tok] = self.TOK_NODE_START + target_node
                ans_pos[b, qi] = pos_ans_tok
                q_hops[b, qi] = hops

            L = min(len(stream), self.seq_len)
            x[b, :L] = stream[:L]

        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(ans_pos).to(device),
            torch.from_numpy(q_hops).to(device),
        )


# ===========================================================================
# Experiment 3: Multi-Chunk RULER Needle-in-a-Haystack (Chunk-Seam Test)
# ===========================================================================

class MultiChunkRulerGenerator:
    """Dense multi-query associative recall across 4 exact chunk zones.

    Places 8 unique (key, value) bindings across 4 zones (2 per zone):
        - Zone 0 ("far"):  Chunk 0 [0%, 25%)
        - Zone 1 ("mid"):  Chunk 1 [25%, 50%)
        - Zone 2 ("seam"): Chunk 2 [50%, 75%) — immediately across the chunk seam!
        - Zone 3 ("near"): Chunk 3 [75%, 88%) — intra-chunk local recall!
    Then queries ALL 8 bindings in randomized order at the end of Chunk 3 [88%, 100%).
    """

    ZONE_NAMES = ("far_chunk0", "mid_chunk1", "seam_chunk2", "near_chunk3")

    def __init__(
        self,
        vocab_size: int = 256,
        seq_len: int = 512,
        n_keys: int = 32,
        n_values: int = 32,
        needles_per_zone: int = 2,
        seed: int = 202,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_keys = n_keys
        self.n_values = n_values
        self.needles_per_zone = needles_per_zone
        self.n_needles = 4 * needles_per_zone
        self.rng = np.random.default_rng(seed)

        self.TOK_PAD = 0
        self.TOK_BIND = 1
        self.TOK_QUERY = 2
        self.TOK_ANS = 3
        self.TOK_KEY_START = 16
        self.TOK_VAL_START = 16 + n_keys
        self.TOK_NOISE_START = 16 + n_keys + n_values
        self.TOK_NOISE_END = max(self.TOK_NOISE_START + 16, vocab_size - 1)

    def bag_of_values_ceiling_pct(self) -> float:
        """Exact accuracy of guessing uniformly among the N seen values (zero key->value binding)."""
        n = float(self.n_needles)
        v = float(self.n_values)
        return 100.0 * (1.0 / n + ((n - 1.0) / n) * (1.0 / v))

    def next_batch(
        self,
        batch_size: int,
        device: torch.device,
        single_query_only: bool = False,
        return_seen_vals: bool = False,
    ):
        """Returns (input_ids, targets, ans_positions, zone_ids[, seen_value_tokens]).

        When `single_query_only=True`, places ONLY ONE query at the end of Chunk 3
        with ZERO prior revealed answers — 100% eliminating the H_N/N process-of-elimination
        confound to prove genuine key->value associative binding!
        """
        n = self.n_needles
        q_count = 1 if single_query_only else n
        chunk_len = self.seq_len // 4
        query_block = n * 4  # Keep binding positions identical across dense & single-query!
        query_start = self.seq_len - query_block - 2

        x = self.rng.integers(self.TOK_NOISE_START, self.TOK_NOISE_END, size=(batch_size, self.seq_len))
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        ans_pos = np.zeros((batch_size, q_count), dtype=np.int64)
        zones = np.zeros((batch_size, q_count), dtype=np.int64)
        seen_vals = np.zeros((batch_size, n), dtype=np.int64)

        needle_zones = np.repeat(np.arange(4), self.needles_per_zone)
        zone_slots = []
        for z in range(4):
            z_lo = z * chunk_len + 6
            z_hi = (z + 1) * chunk_len - 10 if z < 3 else query_start - 8
            zone_slots.append((z_lo, z_hi, np.linspace(z_lo, max(z_lo + 4, z_hi), self.needles_per_zone).astype(np.int64)))

        all_vals = self.rng.integers(0, self.n_values, size=(batch_size, n))
        all_jit = self.rng.integers(-3, 4, size=(batch_size, n))
        seen_vals = self.TOK_VAL_START + all_vals

        for b in range(batch_size):
            keys = self.rng.choice(self.n_keys, size=n, replace=False)
            vals = all_vals[b]
            jit = all_jit[b]

            for z in range(4):
                z_lo, z_hi, slots = zone_slots[z]
                for j in range(self.needles_per_zone):
                    idx = z * self.needles_per_zone + j
                    p = max(z_lo - 2, min(z_hi + 2, int(slots[j] + jit[idx])))
                    x[b, p] = self.TOK_BIND
                    x[b, p + 1] = self.TOK_KEY_START + int(keys[idx])
                    x[b, p + 2] = self.TOK_VAL_START + int(vals[idx])

            order = self.rng.permutation(n)[:q_count]
            for qi, idx in enumerate(order):
                qp = query_start + qi * 4
                x[b, qp] = self.TOK_QUERY
                x[b, qp + 1] = self.TOK_KEY_START + int(keys[idx])
                x[b, qp + 2] = self.TOK_ANS
                x[b, qp + 3] = self.TOK_VAL_START + int(vals[idx])
                y[b, qp + 2] = self.TOK_VAL_START + int(vals[idx])
                ans_pos[b, qi] = qp + 2
                zones[b, qi] = int(needle_zones[idx])

        out = (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(ans_pos).to(device),
            torch.from_numpy(zones).to(device),
        )
        if return_seen_vals:
            return (*out, torch.from_numpy(seen_vals).to(device))
        return out
