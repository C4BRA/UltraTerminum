"""Pure NumPy data batchers & mechanistic generators for JAX/TPU (ZERO PyTorch imports!).

Features:
    - Exact bit-for-bit parity with `src/continuum4/data.py` RNG & disjoint single-pass windows.
    - Optional disk / Google Drive `.npy` shard caching (`cache_dir`) so 50M-200M tokenized
      `FineWeb-Edu` tokens stream ONCE from HuggingFace and reload in <1 second across reconnects!
    - Vectorized `MultiHopReasoningGenerator` and confound-free `MultiChunkRulerGenerator`
      (supporting `single_query_only=True`, `return_seen_vals=True`, and `bag_of_values_ceiling_pct`).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np


def _fineweb_parquet_subdir(dataset_name: str, dataset_config: Optional[str]) -> Optional[str]:
    """Map FineWeb-Edu sample configs (e.g. 'sample-10BT') to their Hub Parquet folder."""
    if dataset_name == "HuggingFaceFW/fineweb-edu" and dataset_config and dataset_config.startswith("sample-"):
        return f"sample/{dataset_config.split('-', 1)[1]}"
    return None


def _reservoir_shuffle_texts(
    raw_iter: Iterator[str],
    seed: int,
    shuffle: bool,
    buffer_size: int = 2048,
) -> Iterator[str]:
    """Bounded-memory streaming reservoir shuffle (`~8 MB` for 2048 FineWeb-Edu docs)."""
    try:
        if not shuffle or buffer_size <= 1:
            for text in raw_iter:
                if text:
                    yield text
            return
        rng = np.random.default_rng(seed)
        buf: List[str] = []
        for text in raw_iter:
            if not text:
                continue
            if len(buf) < buffer_size:
                buf.append(text)
            else:
                idx = int(rng.integers(0, buffer_size))
                yield buf[idx]
                buf[idx] = text
        if buf:
            for idx in rng.permutation(len(buf)):
                yield buf[int(idx)]
    finally:
        close_fn = getattr(raw_iter, "close", None)
        if callable(close_fn):
            close_fn()


def _iter_hf_parquet_texts(
    dataset_name: str,
    subdir: str,
    seed: int,
    shuffle: bool,
    tmp_root: Optional[str] = None,
    batch_size: int = 512,
) -> Iterator[str]:
    """Download one Parquet shard at a time to local disk and read ONLY the `text` column.

    Avoids `datasets` Parquet background prefetching holding multiple 2.15 GB compressed shards
    (16+ GiB decompressed Arrow tables) in RAM on 16 GiB CPU VMs (which causes Cloud Batch
    exit code 50002 swapless page-cache thrashing).
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    entries = list(api.list_repo_tree(repo_id=dataset_name, path_in_repo=subdir, repo_type="dataset"))
    files = sorted(
        e.path for e in entries if getattr(e, "path", "").endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"No .parquet files found under {dataset_name}/{subdir}")
    if shuffle:
        rng = np.random.default_rng(seed)
        files = [files[int(i)] for i in rng.permutation(len(files))]

    base_tmp = tmp_root if (tmp_root and Path(tmp_root).is_dir()) else None
    for idx, rel_path in enumerate(files):
        td = tempfile.mkdtemp(prefix="c4_pq_", dir=base_tmp)
        pf = None
        try:
            t_dl = time.monotonic()
            print(
                f"[data_np] Downloading shard {idx + 1}/{len(files)}: {dataset_name}/{rel_path}",
                flush=True,
            )
            local_file = hf_hub_download(
                repo_id=dataset_name,
                repo_type="dataset",
                filename=rel_path,
                local_dir=td,
            )
            sz_mb = Path(local_file).stat().st_size / 1e6
            print(
                f"[data_np] Downloaded {rel_path} ({sz_mb:.1f} MB) in {time.monotonic() - t_dl:.1f}s; streaming `text` column",
                flush=True,
            )
            pf = pq.ParquetFile(local_file, memory_map=True)
            col_name = "text" if "text" in pf.schema_arrow.names else (
                "content" if "content" in pf.schema_arrow.names else pf.schema_arrow.names[0]
            )
            batch_i = 0
            for rb in pf.iter_batches(batch_size=batch_size, columns=[col_name], use_threads=False):
                vals = rb.column(0).to_pylist()
                del rb
                for v in vals:
                    if v:
                        yield str(v)
                del vals
                batch_i += 1
                if batch_i % 16 == 0:
                    pa.default_memory_pool().release_unused()
        finally:
            if pf is not None:
                close_pf = getattr(pf, "close", None)
                if callable(close_pf):
                    close_pf()
                del pf
            pa.default_memory_pool().release_unused()
            shutil.rmtree(td, ignore_errors=True)


def _iter_hf_datasets_texts(
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    seed: int,
) -> Iterator[str]:
    """Generic HuggingFace `datasets` streaming fallback (e.g. TinyStories)."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    ds = (
        load_dataset(dataset_name, dataset_config, **kwargs)
        if dataset_config is not None
        else load_dataset(dataset_name, **kwargs)
    )
    if split == "train":
        ds = ds.shuffle(seed=seed, buffer_size=2048)
    for row in ds:
        text = row.get("text") or row.get("content") or ""
        if text:
            yield text


class SyntheticStructuredTextBatcher:
    """Offline fallback batcher generating learnable hierarchical token sequences (zero network)."""

    def __init__(self, vocab_size: int = 256, seq_len: int = 128, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.n_motifs = 32
        self.motifs = self.rng.integers(4, vocab_size - 4, size=(self.n_motifs, 6))

    def reset_rng(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        seq = np.zeros((batch_size, self.seq_len + 1), dtype=np.int32)
        for b in range(batch_size):
            pos = 0
            cur_motif = int(self.rng.integers(0, self.n_motifs))
            while pos < self.seq_len + 1:
                m = self.motifs[cur_motif]
                take = min(len(m), self.seq_len + 1 - pos)
                seq[b, pos : pos + take] = m[:take]
                pos += take
                if self.rng.random() < 0.8:
                    cur_motif = (cur_motif + 1) % self.n_motifs
                else:
                    cur_motif = int(self.rng.integers(0, self.n_motifs))
        return seq[:, :-1], seq[:, 1:]


class RealTextBatcher:
    """Streaming GPT-2 BPE / raw-byte batcher with strictly non-overlapping single-pass windows
    and optional atomic `.npy` shard caching (100M int32 tokens = 400 MB)."""

    def __init__(
        self,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: Optional[str] = "sample-10BT",
        split: str = "train",
        seq_len: int = 512,
        seed: int = 42,
        max_cached_tokens: int = 50_000_000,
        byte_mode: bool = False,
        cache_path: Optional[str] = None,
    ) -> None:
        self.seq_len = seq_len
        self.byte_mode = byte_mode

        if cache_path is not None and Path(cache_path).exists():
            arr = np.load(cache_path, mmap_mode=None)
            if arr.size >= max_cached_tokens:
                print(
                    f"[data_np] Loaded cached shard {cache_path} ({max_cached_tokens/1e6:.2f}M / {arr.size/1e6:.2f}M tok)",
                    flush=True,
                )
                self.data = np.ascontiguousarray(arr[:max_cached_tokens], dtype=np.int32)
                self._init_windows(seed)
                return

        if not byte_mode:
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            eot = enc.eot_token
        else:
            enc = None
            eot = 0

        pq_subdir = _fineweb_parquet_subdir(dataset_name, dataset_config)
        if pq_subdir is not None:
            tmp_root = str(Path(cache_path).parent) if cache_path is not None else None
            if tmp_root is not None:
                Path(tmp_root).mkdir(parents=True, exist_ok=True)
            raw_iter = _iter_hf_parquet_texts(
                dataset_name=dataset_name,
                subdir=pq_subdir,
                seed=seed,
                shuffle=(split == "train"),
                tmp_root=tmp_root,
            )
            text_iter: Iterator[str] = _reservoir_shuffle_texts(
                raw_iter, seed=seed, shuffle=(split == "train"), buffer_size=2048
            )
        else:
            text_iter = _iter_hf_datasets_texts(dataset_name, dataset_config, split, seed)

        # Pre-allocate flat int32 buffer (224 MB for 56M tok) to avoid 2x np.concatenate RAM spike.
        data = np.empty(max_cached_tokens, dtype=np.int32)
        total = 0
        t0 = time.monotonic()
        log_every = (
            max(1, min(5_000_000, max_cached_tokens // 4))
            if max_cached_tokens >= 100_000
            else max_cached_tokens + 1
        )
        next_log = log_every
        try:
            for text in text_iter:
                if not text:
                    continue
                if byte_mode:
                    arr = np.frombuffer(text.encode("utf-8", errors="ignore"), dtype=np.uint8)
                else:
                    toks = enc.encode_ordinary(text)
                    toks.append(eot)
                    arr = np.asarray(toks, dtype=np.int32)
                take = min(int(arr.size), max_cached_tokens - total)
                if take > 0:
                    data[total : total + take] = arr[:take]
                    total += take
                if total >= next_log and total < max_cached_tokens:
                    dt_s = max(time.monotonic() - t0, 1e-6)
                    print(
                        f"[data_np] Tokenized {total/1e6:.2f}M / {max_cached_tokens/1e6:.2f}M tok "
                        f"({100.0 * total / max_cached_tokens:.1f}%) | {dt_s:.1f}s | {total/dt_s/1e3:.1f}k tok/s",
                        flush=True,
                    )
                    next_log += log_every
                if total >= max_cached_tokens:
                    break
        finally:
            close_fn = getattr(text_iter, "close", None)
            if callable(close_fn):
                close_fn()

        if total < seq_len + 2:
            raise RuntimeError(f"Loaded too few tokens ({total}) from {dataset_name}")

        self.data = data if total == max_cached_tokens else np.ascontiguousarray(data[:total], dtype=np.int32)

        if cache_path is not None:
            cp = Path(cache_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp.npy")
            np.save(tmp, self.data)
            os.replace(tmp, cp)
            dt_s = max(time.monotonic() - t0, 1e-6)
            print(
                f"[data_np] Saved shard cache -> {cp} ({self.data.nbytes / 1e6:.1f} MB, "
                f"{total/1e6:.2f}M tok in {dt_s:.1f}s)",
                flush=True,
            )

        self._init_windows(seed)

    @classmethod
    def from_array(cls, data: np.ndarray, seq_len: int, seed: int, byte_mode: bool = False) -> "RealTextBatcher":
        obj = object.__new__(cls)
        obj.seq_len = seq_len
        obj.byte_mode = byte_mode
        obj.data = np.ascontiguousarray(data, dtype=np.int32)
        obj._init_windows(seed)
        return obj

    def _init_windows(self, seed: int) -> None:
        self._offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        self._n_win = max((len(self.data) - 1) // self.seq_len, 1)
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self._n_win)
        self._cursor = 0
        self.windows_consumed = 0

    def reset_rng(self, seed: int) -> None:
        self._init_windows(seed)

    def next_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        parts: List[np.ndarray] = []
        need = batch_size
        while need > 0:
            avail = self._n_win - self._cursor
            if avail <= 0:
                self._order = self.rng.permutation(self._n_win)
                self._cursor = 0
                avail = self._n_win
            take = min(need, avail)
            parts.append(self._order[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        win_ids = parts[0] if len(parts) == 1 else np.concatenate(parts)
        self.windows_consumed += int(win_ids.size)
        starts = win_ids * self.seq_len
        batch = self.data[starts[:, None] + self._offsets]
        return batch[:, :-1], batch[:, 1:]

    def next_superbatch(self, n_steps: int, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Pull `(n_steps, batch_size, seq_len)` directly for in-TPU `jax.lax.scan`!"""
        x, y = self.next_batch(n_steps * batch_size)
        return x.reshape(n_steps, batch_size, self.seq_len), y.reshape(n_steps, batch_size, self.seq_len)


def make_text_batchers_np(
    dataset: str = "fineweb_edu",
    seq_len: int = 512,
    vocab_size: int = 50257,
    train_tokens: int = 50_000_000,
    val_tokens: int = 1_000_000,
    seed: int = 42,
    byte_mode: bool = False,
    cache_dir: Optional[str] = None,
):
    """Build `(train_batcher, val_batcher)` with optional `.npy` Drive shard caching."""
    if dataset == "synthetic":
        return (
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed),
            SyntheticStructuredTextBatcher(vocab_size=vocab_size, seq_len=seq_len, seed=seed + 999),
        )

    tok_tag = "bytes" if byte_mode else "gpt2"
    cdir = Path(cache_dir) if cache_dir else None

    if dataset == "tinystories":
        tr_cp = str(cdir / f"tinystories_train_{tok_tag}_{train_tokens}_s{seed}.npy") if cdir else None
        va_cp = str(cdir / f"tinystories_val_{tok_tag}_{val_tokens}_s{seed+1}.npy") if cdir else None
        train_b = RealTextBatcher(
            "roneneldan/TinyStories", dataset_config=None, split="train", seq_len=seq_len,
            seed=seed, max_cached_tokens=train_tokens, byte_mode=byte_mode, cache_path=tr_cp,
        )
        val_b = RealTextBatcher(
            "roneneldan/TinyStories", dataset_config=None, split="validation", seq_len=seq_len,
            seed=seed + 1, max_cached_tokens=val_tokens, byte_mode=byte_mode, cache_path=va_cp,
        )
        return train_b, val_b

    if dataset == "fineweb_edu":
        tot = train_tokens + val_tokens
        cp = str(cdir / f"fineweb_edu_{tok_tag}_{tot}_s{seed}.npy") if cdir else None
        full = RealTextBatcher(
            "HuggingFaceFW/fineweb-edu", dataset_config="sample-10BT", split="train",
            seq_len=seq_len, seed=seed, max_cached_tokens=tot, byte_mode=byte_mode, cache_path=cp,
        )
        split_idx = len(full.data) - val_tokens
        val_b = RealTextBatcher.from_array(full.data[split_idx:].copy(), seq_len=seq_len, seed=seed + 777, byte_mode=byte_mode)
        train_b = RealTextBatcher.from_array(full.data[:split_idx].copy(), seq_len=seq_len, seed=seed, byte_mode=byte_mode)
        return train_b, val_b

    raise ValueError(f"Unknown dataset: {dataset}")


class MultiHopReasoningGenerator:
    """Dense multi-query variable-hop pointer-chasing generator (pure NumPy, matches PyTorch)."""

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
        self.TOK_HOP_START = 16
        self.TOK_NODE_START = 32

    def next_batch(
        self,
        batch_size: int,
        fixed_hops: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_count = self.n_queries
        n_nodes = self.n_nodes
        x = np.full((batch_size, self.seq_len), self.TOK_PAD, dtype=np.int32)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int32)
        ans_pos = np.zeros((batch_size, q_count), dtype=np.int32)
        q_hops = np.zeros((batch_size, q_count), dtype=np.int32)

        edge_len = n_nodes * 3
        q_block = q_count * 5
        n_noise = max(0, self.seq_len - q_block - edge_len)
        if n_noise > 0:
            x[:, edge_len : edge_len + n_noise] = self.rng.integers(
                self.TOK_NOISE_START, self.TOK_HOP_START, size=(batch_size, n_noise), dtype=np.int32
            )

        hop_choices = np.asarray(
            [fixed_hops if fixed_hops is not None else (self.min_hops + (qi % (self.max_hops - self.min_hops + 1)))
             for qi in range(q_count)],
            dtype=np.int32,
        )
        start_nodes = self.rng.integers(0, n_nodes, size=(batch_size, q_count), dtype=np.int32)
        q_base_start = edge_len + n_noise

        for b in range(batch_size):
            perm = self.rng.permutation(n_nodes)
            inv = np.empty(n_nodes, dtype=np.int32)
            inv[perm] = np.arange(n_nodes, dtype=np.int32)
            order = self.rng.permutation(n_nodes)
            u_arr = perm[order]
            v_arr = perm[(order + 1) % n_nodes]
            e_idx = np.arange(n_nodes) * 3
            x[b, e_idx] = self.TOK_EDGE
            x[b, e_idx + 1] = self.TOK_NODE_START + u_arr
            x[b, e_idx + 2] = self.TOK_NODE_START + v_arr

            for qi in range(q_count):
                base = q_base_start + qi * 5
                if base + 5 > self.seq_len:
                    break
                h = int(hop_choices[qi])
                sn = int(start_nodes[b, qi])
                tn = int(perm[(inv[sn] + h) % n_nodes])
                x[b, base] = self.TOK_QUERY
                x[b, base + 1] = self.TOK_NODE_START + sn
                x[b, base + 2] = self.TOK_HOP_START + h
                x[b, base + 3] = self.TOK_ANS
                x[b, base + 4] = self.TOK_NODE_START + tn
                y[b, base + 3] = self.TOK_NODE_START + tn
                ans_pos[b, qi] = base + 3
                q_hops[b, qi] = h

        return x, y, ans_pos, q_hops


class MultiChunkRulerGenerator:
    """Confound-free dense & single-query associative recall across 4 chunk zones (pure NumPy)."""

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
        n = float(self.n_needles)
        v = float(self.n_values)
        return 100.0 * (1.0 / n + ((n - 1.0) / n) * (1.0 / v))

    def next_batch(
        self,
        batch_size: int,
        single_query_only: bool = False,
        return_seen_vals: bool = False,
    ):
        n = self.n_needles
        q_count = 1 if single_query_only else n
        chunk_len = self.seq_len // 4
        query_block = n * 4
        query_start = self.seq_len - query_block - 2

        x = self.rng.integers(self.TOK_NOISE_START, self.TOK_NOISE_END, size=(batch_size, self.seq_len), dtype=np.int32)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int32)
        ans_pos = np.zeros((batch_size, q_count), dtype=np.int32)
        zones = np.zeros((batch_size, q_count), dtype=np.int32)

        needle_zones = np.repeat(np.arange(4, dtype=np.int32), self.needles_per_zone)
        zone_slots = []
        for z in range(4):
            z_lo = z * chunk_len + 6
            z_hi = (z + 1) * chunk_len - 10 if z < 3 else query_start - 8
            zone_slots.append((z_lo, z_hi, np.linspace(z_lo, max(z_lo + 4, z_hi), self.needles_per_zone).astype(np.int64)))

        all_vals = self.rng.integers(0, self.n_values, size=(batch_size, n), dtype=np.int32)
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

        out = (x, y, ans_pos, zones)
        return (*out, seen_vals) if return_seen_vals else out
