"""Shared TPU/JAX training, evaluation, sharding, hardware detection, and JSON utilities.

Key TPU optimizations:
    - Single & multi-chip data parallelism via `jax.sharding.Mesh` + `NamedSharding(P('data', None))`
      (identical code on `v6e-1`, `v5e-1`, `v5e-4/8`, `v6e-4/8`, `v2-8`, `v3-8`, and CPU!).
    - In-place parameter/optimizer donation (`donate_argnums=(0, 1, 2)`) to cut HBM usage inside
      `v6e-1`'s 31.25 GiB limit.
    - Pure `nnx.split(model, nnx.Param, BufferState)` + `optax.adamw` (100% immune to Flax
      `nnx.Optimizer` signature drift across versions!).
    - Excludes one-time XLA compile time from steady-state `tok/s` AND reports `compile_sec` clearly.
"""

from __future__ import annotations

from functools import partial
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from continuum4_jax.mhc import BufferState
from continuum4_jax.sigreg import compute_collapse_diagnostics_np


def get_tpu_hardware_info() -> Dict[str, Any]:
    devs = jax.devices()
    d0 = devs[0]
    kind = getattr(d0, "device_kind", str(d0.platform))
    n_dev = len(devs)
    mem_bytes = None
    try:
        ms = d0.memory_stats()
        if ms and "bytes_limit" in ms:
            mem_bytes = int(ms["bytes_limit"])
    except Exception:
        pass
    hbm_gib = round(mem_bytes / (1024**3), 2) if mem_bytes else None

    uk = kind.upper()
    if d0.platform == "tpu":
        if "V6" in uk or "TRILLIUM" in uk:
            profile = f"v6e-{n_dev}"
        elif "V5E" in uk or "V5 LITE" in uk:
            profile = f"v5e-{n_dev}"
        elif "V5P" in uk:
            profile = f"v5p-{n_dev}"
        elif "V4" in uk:
            profile = f"v4-{n_dev}"
        elif "V3" in uk:
            profile = f"v3-{n_dev}"
        elif "V2" in uk:
            profile = f"v2-{n_dev}"
        else:
            profile = f"tpu-{n_dev}"
    else:
        profile = f"{d0.platform}-{n_dev}"

    return {
        "backend": jax.default_backend(),
        "device_kind": kind,
        "device_count": n_dev,
        "profile": profile,
        "hbm_gib_per_chip": hbm_gib,
        "total_hbm_gib": round(hbm_gib * n_dev, 2) if hbm_gib else None,
        "jax_version": jax.__version__,
        "optax_version": optax.__version__,
        "has_ragged_dot": hasattr(jax.lax, "ragged_dot"),
    }


def get_peak_hbm_mb() -> float:
    peak = 0.0
    for d in jax.local_devices():
        try:
            ms = d.memory_stats()
            if ms:
                b = ms.get("peak_bytes_in_use") or ms.get("bytes_in_use") or 0
                peak = max(peak, float(b) / (1024.0 * 1024.0))
        except Exception:
            pass
    return round(peak, 1)


def make_data_sharding() -> Tuple[Mesh, NamedSharding, NamedSharding]:
    """Return `(mesh, replicated_sharding, batch_2d_sharding)` for 1-chip or multi-chip TPU."""
    mesh = Mesh(np.array(jax.devices()), ("data",))
    rep = NamedSharding(mesh, P())
    sharded_2d = NamedSharding(mesh, P("data", None))
    return mesh, rep, sharded_2d


def _decay_mask(params) -> Any:
    """Apply weight decay only to >=2D non-norm/non-embedding kernels (matches PyTorch `make_optimizer`)."""
    def _keep(path, leaf):
        if leaf.ndim < 2:
            return False
        key_str = "/".join(str(k) for k in path).lower()
        for skip in ("norm", "emb", "bias"):
            if skip in key_str:
                return False
        return True
    return jax.tree_util.tree_map_with_path(_keep, params)


def make_tx(params, total_steps: int, base_lr: float = 5e-4, weight_decay: float = 0.1, warmup_steps: Optional[int] = None) -> optax.GradientTransformation:
    warmup = warmup_steps if warmup_steps is not None else max(20, total_steps // 10)
    warmup = min(warmup, max(total_steps - 1, 1))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=base_lr / float(max(warmup, 1)),
        peak_value=base_lr,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=base_lr * 0.1,
    )
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=weight_decay, mask=_decay_mask(params)),
    )


def reset_batcher_rng(batcher: Any, seed: int) -> None:
    if hasattr(batcher, "reset_rng"):
        batcher.reset_rng(seed)
    elif hasattr(batcher, "rng"):
        batcher.rng = np.random.default_rng(seed)


def compute_mean_std(values: List[float]) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"mean": round(mean, 3), "std": round(std, 3), "n": n}


def make_lm_train_step(graphdef, tx, grad_accum: int = 1, phase_override: Optional[int] = None):
    """Build a donated, compiled `@jax.jit` LM training step with functional primal-dual updates."""

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(params, buffers, opt_state, x_micro, y_micro, rng_key):
        # x_micro, y_micro: (grad_accum, B, T)
        def _loss_fn(p, xm, ym, rk):
            m = nnx.merge(graphdef, p, buffers)
            out = m(
                xm, ym, training=True, need_logits=False,
                return_diag_tensors=False, phase_override=phase_override, rng_key=rk,
            )
            aux = (
                out["ce_loss"],
                out.get("sigreg_loss", jnp.zeros((), dtype=jnp.float32)),
                out.get("world_loss", jnp.zeros((), dtype=jnp.float32)),
                out["core_stats"],
            )
            return out["loss"], aux

        vag = jax.value_and_grad(_loss_fn, has_aux=True)

        if grad_accum == 1:
            (_, (ce, sig, wl, stats)), grads = vag(params, x_micro[0], y_micro[0], rng_key)
        else:
            keys = jax.random.split(rng_key, grad_accum)

            def _accum(carry, inp):
                g_acc, ce_acc, sig_acc, wl_acc, st_acc = carry
                xm, ym, rk = inp
                (_, (ce_i, sig_i, wl_i, st_i)), g_i = vag(params, xm, ym, rk)
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_i)
                st_acc = jax.tree_util.tree_map(lambda a, b: a + b, st_acc, st_i)
                return (g_acc, ce_acc + ce_i, sig_acc + sig_i, wl_acc + wl_i, st_acc), None

            # First microbatch initializes `st_acc` shape cleanly
            (_, (ce0, sig0, wl0, st0)), g0 = vag(params, x_micro[0], y_micro[0], keys[0])
            init_carry = (g0, ce0, sig0, wl0, st0)
            (g_sum, ce_sum, sig_sum, wl_sum, stats), _ = jax.lax.scan(
                _accum, init_carry, (x_micro[1:], y_micro[1:], keys[1:])
            )
            inv = 1.0 / float(grad_accum)
            grads = jax.tree_util.tree_map(lambda g: g * inv, g_sum)
            ce, sig, wl = ce_sum * inv, sig_sum * inv, wl_sum * inv

        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        # Functional out-of-graph primal-dual MoE/depth/fast-pool update
        m_upd = nnx.merge(graphdef, new_params, buffers)
        m_upd.apply_primal_dual(stats)
        _, _, new_buffers = nnx.split(m_upd, nnx.Param, BufferState)

        return new_params, new_buffers, new_opt_state, (ce, sig, wl)

    return train_step


def make_lm_eval_step(graphdef, phase_override: Optional[int] = None):
    @jax.jit
    def eval_step(params, buffers, x, y, rng_key):
        m = nnx.merge(graphdef, params, buffers)
        out = m(
            x, y, training=False, need_logits=False,
            return_diag_tensors=True, phase_override=phase_override, rng_key=rng_key,
        )
        res = {"ce_loss": out["ce_loss"]}
        for k in ("mean_surprise", "world_r2_h1", "world_r2_mean", "slow_prior_r2", "loop_monotonic_gain"):
            if k in out:
                res[k] = out[k]
        if "concepts_diag" in out:
            res["concepts_diag"] = out["concepts_diag"]
        if "aux_concepts_diag" in out:
            res["aux_concepts_diag"] = out["aux_concepts_diag"]
        return res

    return eval_step


def evaluate_lm_jax(
    eval_step,
    params,
    buffers,
    val_batcher,
    batch_size: int,
    n_batches: int = 16,
    sharded_2d: Optional[NamedSharding] = None,
    compression_ratio: Optional[float] = None,
    fast_state_mb: Optional[float] = None,
) -> Dict[str, float]:
    total_ce = 0.0
    extra_sums: Dict[str, float] = {}
    extra_cnt: Dict[str, int] = {}
    pooled_c: List[np.ndarray] = []
    pooled_aux: List[np.ndarray] = []

    for i in range(n_batches):
        xb, yb = val_batcher.next_batch(batch_size)
        if sharded_2d is not None:
            xb = jax.device_put(xb, sharded_2d)
            yb = jax.device_put(yb, sharded_2d)
        out = eval_step(params, buffers, xb, yb, jax.random.PRNGKey(9000 + i))
        total_ce += float(out["ce_loss"])
        if "concepts_diag" in out and len(pooled_c) < 16:
            pooled_c.append(np.asarray(out["concepts_diag"]))
        if "aux_concepts_diag" in out and len(pooled_aux) < 16:
            pooled_aux.append(np.asarray(out["aux_concepts_diag"]))
        for k in ("mean_surprise", "world_r2_h1", "world_r2_mean", "slow_prior_r2", "loop_monotonic_gain"):
            if k in out:
                extra_sums[k] = extra_sums.get(k, 0.0) + float(out[k])
                extra_cnt[k] = extra_cnt.get(k, 0) + 1

    mean_ce = total_ce / max(n_batches, 1)
    res: Dict[str, float] = {
        "val_ce": mean_ce,
        "val_ppl": math.exp(min(mean_ce, 20.0)),
    }
    if compression_ratio is not None:
        res["compression_ratio"] = compression_ratio
    if fast_state_mb is not None:
        res["fast_state_mb_per_seq"] = fast_state_mb
    for k, s in extra_sums.items():
        res[k] = s / max(extra_cnt[k], 1)
    if pooled_c:
        res.update(compute_collapse_diagnostics_np(np.concatenate(pooled_c, axis=0)))
    if pooled_aux:
        ad = compute_collapse_diagnostics_np(np.concatenate(pooled_aux, axis=0))
        res["concepts_eff_rank_ratio"] = ad["effective_rank_ratio"]
        res["concepts_off_diag_cov_rms"] = ad["off_diag_cov_rms"]
    return res


def train_language_model_jax(
    model: nnx.Module,
    train_batcher,
    val_batcher,
    steps: int,
    batch_size: int,
    lr: float = 5e-4,
    grad_accum: int = 1,
    eval_every: int = 150,
    eval_batches: int = 16,
    weight_decay: float = 0.1,
    seed: int = 42,
    label: str = "model",
) -> Dict[str, Any]:
    """Train a JAX/Flax NNX LM with donated XLA JIT, multi-chip sharding, and exact timing."""
    n_dev = jax.device_count()
    assert batch_size % n_dev == 0, f"batch_size ({batch_size}) must be divisible by device_count ({n_dev})"
    mesh, rep, sharded_2d = make_data_sharding()
    sharded_3d = NamedSharding(mesh, P(None, "data", None))

    graphdef, params, buffers = nnx.split(model, nnx.Param, BufferState)
    tx = make_tx(params, total_steps=steps, base_lr=lr, weight_decay=weight_decay)
    opt_state = tx.init(params)

    params = jax.device_put(params, rep)
    buffers = jax.device_put(buffers, rep)
    opt_state = jax.device_put(opt_state, rep)

    train_step = make_lm_train_step(graphdef, tx, grad_accum=grad_accum)
    eval_step = make_lm_eval_step(graphdef)

    comp_ratio = float(model.chunker.stride) if hasattr(model, "chunker") else None
    fast_mb = None
    if getattr(model, "fast_pool", None) is not None and model.cfg.ulacet_enabled_for_phase():
        fast_mb = model.fast_pool.init_state(1, model.compute_dtype).bytes_per_sequence() / (1024.0 * 1024.0)

    rng = jax.random.PRNGKey(seed)
    compile_sec = 0.0
    train_elapsed = 0.0
    steady_tokens = 0
    total_tokens = 0
    history: List[Dict[str, Any]] = []
    t_seg = time.perf_counter()

    for step in range(steps):
        rng, sk = jax.random.split(rng)
        xs, ys = [], []
        for _ in range(grad_accum):
            xb, yb = train_batcher.next_batch(batch_size)
            xs.append(xb)
            ys.append(yb)
        x_m = jax.device_put(np.stack(xs, axis=0), sharded_3d)
        y_m = jax.device_put(np.stack(ys, axis=0), sharded_3d)
        step_toks = int(x_m.size)
        total_tokens += step_toks

        if step == 0:
            t_c0 = time.perf_counter()
            params, buffers, opt_state, (ce, sig, wl) = train_step(params, buffers, opt_state, x_m, y_m, sk)
            jax.block_until_ready(ce)
            compile_sec = time.perf_counter() - t_c0
            print(f"[{label}] XLA compiled + step 1 done in {compile_sec:.1f}s")
            t_seg = time.perf_counter()
        else:
            params, buffers, opt_state, (ce, sig, wl) = train_step(params, buffers, opt_state, x_m, y_m, sk)
            steady_tokens += step_toks

        is_log = ((step + 1) % eval_every == 0) or (step == steps - 1)
        if is_log:
            jax.block_until_ready(ce)
            if step > 0:
                train_elapsed += time.perf_counter() - t_seg

            m_host = nnx.merge(graphdef, params, buffers)
            buf_stats = m_host.buffer_metrics_host()
            val_m = evaluate_lm_jax(
                eval_step, params, buffers, val_batcher, batch_size=batch_size,
                n_batches=eval_batches, sharded_2d=sharded_2d,
                compression_ratio=comp_ratio, fast_state_mb=fast_mb,
            )
            tps = steady_tokens / max(train_elapsed, 1e-6) if steady_tokens > 0 else total_tokens / max(compile_sec, 1e-6)
            rec = {
                "step": step + 1,
                "tokens_seen": total_tokens,
                "elapsed_sec": round(train_elapsed, 2),
                "train_ce": round(float(ce), 4),
                "val_ce": round(val_m["val_ce"], 4),
                "val_ppl": round(val_m["val_ppl"], 3),
                "tok_per_sec": round(tps, 1),
                **{k: round(v, 4) for k, v in buf_stats.items()},
                **{k: round(v, 4) for k, v in val_m.items() if k not in ("val_ce", "val_ppl")},
            }
            if hasattr(model, "sigreg"):
                rec["sigreg_loss"] = round(float(sig), 5)
                rec["world_loss"] = round(float(wl), 5)
            history.append(rec)
            print(
                f"[{label}] step {step+1}/{steps} ({train_elapsed:.0f}s) | train_ce={rec['train_ce']:.3f} "
                f"val_ce={rec['val_ce']:.3f} val_ppl={rec['val_ppl']:.2f} tok/s={rec['tok_per_sec']:.0f}"
                + (f" eff_rank={rec.get('effective_rank_ratio', 0):.3f}" if "effective_rank_ratio" in rec else "")
                + (f" r2={rec.get('world_r2_h1', 0):.3f}" if "world_r2_h1" in rec else "")
                + (f" cv={rec.get('moe_load_cv', 0):.3f}" if "moe_load_cv" in rec else "")
            )
            t_seg = time.perf_counter()

    avg_tps = steady_tokens / max(train_elapsed, 1e-6) if steady_tokens > 0 else total_tokens / max(compile_sec, 1e-6)
    return {
        "label": label,
        "steps": steps,
        "total_tokens": total_tokens,
        "compile_sec": round(compile_sec, 2),
        "elapsed_sec": round(train_elapsed, 2),
        "avg_tok_per_sec": round(avg_tps, 1),
        "peak_hbm_mb": get_peak_hbm_mb(),
        "final": history[-1] if history else {},
        "history": history,
    }


def save_result_summary(summary: Dict[str, Any], out_path: str) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2)
    p.write_text(text)

    drive_root = Path("/content/drive/MyDrive/UltraTerminum_Results")
    if Path("/content/drive/MyDrive").exists():
        drive_root.mkdir(parents=True, exist_ok=True)
        (drive_root / p.name).write_text(text)

    print("\n" + "=" * 72)
    print("COPY-PASTE THIS RESULT_SUMMARY.json BACK TO GEMINI:")
    print("=" * 72)
    print(text)
    print("=" * 72 + "\n")
