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
        max_cached_tokens: int = 4_000_000,
    ) -> None:
        import tiktoken
        from datasets import load_dataset

        self.seq_len = seq_len
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc.eot_token

        kwargs = {"split": split, "streaming": True}
        if dataset_config is not None:
            ds = load_dataset(dataset_name, dataset_config, **kwargs)
        else:
            ds = load_dataset(dataset_name, **kwargs)

        if split == "train":
            ds = ds.shuffle(seed=seed, buffer_size=2048)

        # Pre-tokenize a clean contiguous ring buffer in RAM for fast, zero-stall GPU feeding
        tokens: List[int] = []
        for row in ds:
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            tokens.extend(self.enc.encode_ordinary(text))
            tokens.append(self.eot)
            if len(tokens) >= max_cached_tokens:
                break

        if len(tokens) < seq_len + 2:
            raise RuntimeError(f"Loaded too few tokens ({len(tokens)}) from {dataset_name}")

        self.data = np.asarray(tokens, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - (self.seq_len + 1)
        starts = self.rng.integers(0, max_start, size=batch_size)
        batch = np.stack([self.data[s : s + self.seq_len + 1] for s in starts], axis=0)
        t = torch.from_numpy(batch).to(device)
        return t[:, :-1], t[:, 1:]


def make_text_batchers(
    dataset: str = "tinystories",
    seq_len: int = 512,
    vocab_size: int = 50257,
    train_tokens: int = 6_000_000,
    val_tokens: int = 400_000,
    seed: int = 42,
):
    """Build (train_batcher, val_batcher) for Colab real text or offline synthetic smoke tests."""
    if dataset == "synthetic":
        return (
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed),
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed + 999),
        )
    if dataset == "tinystories":
        train_b = RealTextBatcher(
            "roneneldan/TinyStories", split="train", seq_len=seq_len, seed=seed, max_cached_tokens=train_tokens
        )
        val_b = RealTextBatcher(
            "roneneldan/TinyStories", split="validation", seq_len=seq_len, seed=seed + 1, max_cached_tokens=val_tokens
        )
        return train_b, val_b
    if dataset == "fineweb_edu":
        # Sample-10BT streaming slice of FineWeb-Edu (carve val from distinct seed/offset)
        full = RealTextBatcher(
            "HuggingFaceFW/fineweb-edu",
            dataset_config="sample-10BT",
            split="train",
            seq_len=seq_len,
            seed=seed,
            max_cached_tokens=train_tokens + val_tokens,
        )
        split_idx = len(full.data) - val_tokens
        val_b = object.__new__(RealTextBatcher)
        val_b.seq_len = seq_len
        val_b.data = full.data[split_idx:].copy()
        val_b.rng = np.random.default_rng(seed + 777)
        full.data = full.data[:split_idx].copy()
        return full, val_b
    raise ValueError(f"Unknown dataset: {dataset}")


# ===========================================================================
# Experiment 2: Multi-Hop Pointer-Chasing & Associative State Tracking
# ===========================================================================

class MultiHopReasoningGenerator:
    """Variable-hop pointer-chasing reasoning task (1-hop, 2-hop, 3-hop, 4-hop).

    Format per sequence (pure token IDs inside [0, vocab_size)):
        [EDGE k1 v1] [EDGE k2 v2] ... [DISTRACTORS] [QUERY start_key hops] -> [ANSWER target_val]
    Targets mask out everything except the final answer token (and optionally intermediate
    edges for language modeling stability), cleanly isolating latent multi-step reasoning depth!
    """

    def __init__(
        self,
        vocab_size: int = 512,
        seq_len: int = 256,
        n_nodes: int = 48,
        min_hops: int = 1,
        max_hops: int = 4,
        seed: int = 101,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_nodes = min(n_nodes, vocab_size - 32)
        self.min_hops = min_hops
        self.max_hops = max_hops
        self.rng = np.random.default_rng(seed)

        # Reserved special token IDs
        self.TOK_PAD = 0
        self.TOK_EDGE = 1
        self.TOK_QUERY = 2
        self.TOK_ANS = 3
        self.TOK_NOISE_START = 4
        self.TOK_NODE_START = 32  # Nodes live in [32, 32 + n_nodes)
        self.TOK_HOP_START = 16   # Hop count tokens in [16, 16 + 8)

    def next_batch(
        self,
        batch_size: int,
        device: torch.device,
        fixed_hops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (input_ids, targets_with_ignore_index, answer_positions)."""
        x = np.full((batch_size, self.seq_len), self.TOK_PAD, dtype=np.int64)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        ans_pos = np.zeros((batch_size,), dtype=np.int64)

        for b in range(batch_size):
            hops = fixed_hops if fixed_hops is not None else int(self.rng.integers(self.min_hops, self.max_hops + 1))
            # Build random permutation graph (cycle-free chain of length >= max_hops + 1)
            perm = self.rng.permutation(self.n_nodes)
            edges = [(int(perm[i]), int(perm[(i + 1) % self.n_nodes])) for i in range(min(24, self.n_nodes))]
            self.rng.shuffle(edges)
            adj = dict(edges)

            # Pick a start node guaranteed to have `hops` valid transitions
            start_node = int(perm[0])
            cur = start_node
            for _ in range(hops):
                cur = adj[cur]
            target_node = cur

            # Assemble tokens: edge list + random distractor tokens + query + answer
            stream: List[int] = []
            for u, v in edges:
                stream.extend([self.TOK_EDGE, self.TOK_NODE_START + u, self.TOK_NODE_START + v])

            # Pad middle with structured distractor noise so total length hits seq_len - 5
            n_noise = max(0, self.seq_len - 5 - len(stream))
            if n_noise > 0:
                noise = self.rng.integers(self.TOK_NOISE_START, self.TOK_HOP_START, size=n_noise).tolist()
                stream.extend(noise)
            stream = stream[: self.seq_len - 5]

            stream.extend([
                self.TOK_QUERY,
                self.TOK_NODE_START + start_node,
                self.TOK_HOP_START + hops,
                self.TOK_ANS,
            ])
            q_end = len(stream) - 1  # position of TOK_ANS -> predicts target_node!
            stream.append(self.TOK_NODE_START + target_node)

            L = min(len(stream), self.seq_len)
            x[b, :L] = stream[:L]
            # Standard next-token target on answer position (+ optional light LM supervision on edges)
            y[b, q_end] = self.TOK_NODE_START + target_node
            ans_pos[b] = q_end

        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(ans_pos).to(device),
        )


# ===========================================================================
# Experiment 3: Multi-Chunk RULER Needle-in-a-Haystack (Chunk-Seam Test)
# ===========================================================================

class MultiChunkRulerGenerator:
    """Multi-key associative recall across long sequences with controlled needle distance.

    Explicitly tracks whether each query retrieves a needle from:
        - "intra_chunk": Same chunk as query (tests local KDA/SWA)
        - "cross_1_seam": 1 chunk earlier (tests chunk-boundary handoff seam!)
        - "far_chunks": 2+ chunks earlier (tests Elastic Fisher persistence against forgetting!)
    """

    def __init__(
        self,
        vocab_size: int = 512,
        seq_len: int = 1024,
        n_keys: int = 64,
        n_values: int = 64,
        n_needles: int = 6,
        seed: int = 202,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.n_keys = n_keys
        self.n_values = n_values
        self.n_needles = n_needles
        self.rng = np.random.default_rng(seed)

        self.TOK_PAD = 0
        self.TOK_BIND = 1
        self.TOK_QUERY = 2
        self.TOK_ANS = 3
        self.TOK_KEY_START = 32
        self.TOK_VAL_START = 32 + n_keys
        self.TOK_NOISE_START = 32 + n_keys + n_values
        self.TOK_NOISE_END = max(self.TOK_NOISE_START + 32, vocab_size - 1)

    def next_batch(
        self,
        batch_size: int,
        device: torch.device,
        needle_position_frac: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (input_ids, targets, ans_positions, needle_distance_tokens)."""
        x = self.rng.integers(self.TOK_NOISE_START, self.TOK_NOISE_END, size=(batch_size, self.seq_len))
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        ans_pos = np.zeros((batch_size,), dtype=np.int64)
        distances = np.zeros((batch_size,), dtype=np.int64)

        for b in range(batch_size):
            keys = self.rng.choice(self.n_keys, size=self.n_needles, replace=False)
            vals = self.rng.integers(0, self.n_values, size=self.n_needles)

            # Place needles spread across [4, seq_len - 16]
            positions = np.linspace(8, self.seq_len - 24, self.n_needles).astype(np.int64)
            # Jitter positions slightly unless exact needle_position_frac requested
            if needle_position_frac is not None:
                target_idx = 0
                positions[0] = int(max(4, min(self.seq_len - 16, needle_position_frac * (self.seq_len - 16))))
            else:
                jitter = self.rng.integers(-6, 7, size=self.n_needles)
                positions = np.clip(positions + jitter, 4, self.seq_len - 20)
                target_idx = int(self.rng.integers(0, self.n_needles))

            for i in range(self.n_needles):
                p = int(positions[i])
                x[b, p] = self.TOK_BIND
                x[b, p + 1] = self.TOK_KEY_START + int(keys[i])
                x[b, p + 2] = self.TOK_VAL_START + int(vals[i])

            # Place query at end of sequence
            q_pos = self.seq_len - 4
            x[b, q_pos] = self.TOK_QUERY
            x[b, q_pos + 1] = self.TOK_KEY_START + int(keys[target_idx])
            x[b, q_pos + 2] = self.TOK_ANS
            x[b, q_pos + 3] = self.TOK_VAL_START + int(vals[target_idx])

            y[b, q_pos + 2] = self.TOK_VAL_START + int(vals[target_idx])
            ans_pos[b] = q_pos + 2
            distances[b] = q_pos - int(positions[target_idx])

        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(ans_pos).to(device),
            torch.from_numpy(distances).to(device),
        )
