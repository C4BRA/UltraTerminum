"""One-time CPU-only token shard generator for GCS / local cache reuse.

Streams and tokenizes datasets ONCE using `continuum4_jax.data_np.make_text_batchers_np`
(zero PyTorch or JAX/TPU imports), so expensive TPU jobs reload `.npy` shards in <1s
instead of spending accelerator minutes downloading/tokenizing text.

Default `fineweb_edu` parameters (`--train-tokens 55000000 --val-tokens 1000000 --seed 42`)
produce `fineweb_edu_gpt2_56000000_s42.npy` (~224 MB), shared verbatim by:
    - `experiments_jax/exp6_fineweb_showdown.py --train-tokens 55000000`
    - `experiments_jax/exp7_mhc_depth_lm.py --train-tokens 55000000`
    - `experiments_jax/exp4_integration_showdown.py --train-tokens 55000000`
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _load_data_np():
    """Load `src/continuum4_jax/data_np.py` without executing `continuum4_jax/__init__.py` (which imports JAX)."""
    mod_path = Path(__file__).resolve().parents[1] / "src" / "continuum4_jax" / "data_np.py"
    spec = importlib.util.spec_from_file_location("_c4_data_np", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load data_np from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_text_batchers_np = _load_data_np().make_text_batchers_np


def _sha256_prefix(path: Path, n_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        remaining = n_bytes
        while remaining > 0:
            chunk = f.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare cached .npy token shards on CPU.")
    parser.add_argument("--dataset", choices=["fineweb_edu", "tinystories", "synthetic"], default="fineweb_edu")
    parser.add_argument("--train-tokens", type=int, default=55_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--byte-mode", action="store_true")
    parser.add_argument("--cache-dir", type=str, required=True, help="Local destination folder for .npy shard(s)")
    parser.add_argument(
        "--mirror-dir",
        type=str,
        default="",
        help="Optional GCS FUSE mount folder (e.g. /mnt/disks/gcs/shards). Written via staging copy.",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mirror_dir = Path(args.mirror_dir) if args.mirror_dir.strip() else None

    tok_tag = "bytes" if args.byte_mode else "gpt2"
    expected_files = []
    if args.dataset == "fineweb_edu":
        tot = args.train_tokens + args.val_tokens
        expected_files = [f"fineweb_edu_{tok_tag}_{tot}_s{args.seed}.npy"]
    elif args.dataset == "tinystories":
        expected_files = [
            f"tinystories_train_{tok_tag}_{args.train_tokens}_s{args.seed}.npy",
            f"tinystories_val_{tok_tag}_{args.val_tokens}_s{args.seed + 1}.npy",
        ]

    # Idempotent fast-path: skip streaming if mirror already holds all expected shards.
    if mirror_dir is not None and expected_files and all((mirror_dir / fn).exists() for fn in expected_files):
        info = []
        for fn in expected_files:
            mp = mirror_dir / fn
            info.append({"file": fn, "bytes": mp.stat().st_size, "status": "already_cached_in_mirror"})
        print(json.dumps({"dataset": args.dataset, "skipped": True, "shards": info}, indent=2))
        return

    t0 = time.monotonic()
    vocab_size = 256 if (args.dataset == "synthetic" or args.byte_mode) else 50257
    train_b, val_b = make_text_batchers_np(
        dataset=args.dataset,
        seq_len=args.seq_len,
        vocab_size=vocab_size,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        seed=args.seed,
        byte_mode=args.byte_mode,
        cache_dir=str(cache_dir),
    )
    elapsed = round(time.monotonic() - t0, 2)

    shards_meta = []
    for fn in expected_files:
        local_p = cache_dir / fn
        if not local_p.exists():
            raise FileNotFoundError(f"Expected shard not written: {local_p}")
        entry = {
            "file": fn,
            "bytes": local_p.stat().st_size,
            "sha256_prefix_16mb": _sha256_prefix(local_p),
            "local_path": str(local_p),
        }
        if mirror_dir is not None:
            mirror_dir.mkdir(parents=True, exist_ok=True)
            dst = mirror_dir / fn
            tmp = mirror_dir / f".{fn}.part.{os.getpid()}"
            shutil.copyfile(local_p, tmp)
            os.replace(tmp, dst)
            entry["mirror_path"] = str(dst)
        shards_meta.append(entry)

    manifest = {
        "dataset": args.dataset,
        "train_tokens": args.train_tokens,
        "val_tokens": args.val_tokens,
        "seq_len": args.seq_len,
        "seed": args.seed,
        "byte_mode": args.byte_mode,
        "elapsed_sec": elapsed,
        "train_data_len": int(len(train_b.data)) if hasattr(train_b, "data") else None,
        "val_data_len": int(len(val_b.data)) if hasattr(val_b, "data") else None,
        "shards": shards_meta,
    }
    manifest_name = f"manifest_{args.dataset}_{tok_tag}_{args.train_tokens}_s{args.seed}.json"
    (cache_dir / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        (mirror_dir / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
