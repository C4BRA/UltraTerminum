# UltraTerminum — Continuum-4 (`C4`) Experimental Suite

**Continuum-4 (`C4`)** is a falsifiable PyTorch research suite testing a four-pillar neural architecture (`KDA/SWA`, `4-lane Birkhoff mHC` looped recurrence, `SIGReg + Weak-SIGReg` latent world model, `uLaCET-MoE` fast weights, and `Aux-Loss-Free Primal-Dual MoE`).

> **v4 Pruned Status (after Rounds 1–3 on Colab T4/L4):**
> - **Kept:** `KDA/SWA + GQA-MoE + 4-lane mHC` backbone (`8.858` vs `8.944` PPL `Baseline-MoE` on `19.66M` single-pass TinyStories tokens with `35.7%` fewer total params & `34.6%` less VRAM), `Aux-Loss-Free MoE` (`0` dead experts, fused `F.grouped_mm`), calibrated `SIGReg λ=0.03` (`-0.39%` PPL vs `NoSIGReg`, `2.48×` effective rank).
> - **Pruned from BPE default (killed by `Exp 5` / `Exp 3 v3`):** `H-Net` 4× dynamic chunking on BPE (`+0.01%` vs `FixedStride4`, `+8.51%` worse than `NoChunk`), layer-0 hashed `Engram` at micro scale (`+1.85%` worse PPL), and `GAP` residual write targets in `uLaCET` (lost 3/3 seeds to raw `FullTarget`: `8.2%` vs `17.8%`).
> - **Under v4 retest:** `FineWeb-Edu` generalization & world-head normalized `R²` (`Exp 6`), `KDA` vs `mHC` vs `K=2/4` looping on real text (`Exp 7`), and aux-loss-free synthetic `Exp 2` & `Exp 3`.

---

## Colab Notebooks (TPU `v6e-1` JAX & GPU PyTorch)

- **Native JAX / TPU Runner (`v6e-1` Trillium, `v5e-*`, `v2-8`/`v3-8` — Recommended):** https://colab.research.google.com/github/C4BRA/UltraTerminum/blob/main/notebooks/02_continuum4_jax_tpu_runner.ipynb
  - Uses `Flax NNX` + `Optax`, `jax.lax.ragged_dot` MoE, `jax.nn.dot_product_attention` (native GQA + SWA), `jax.lax.scan` KDA & Stage-2 `uLaCET-MoE`, rematerialized chunked CE, `jax.sharding.Mesh` single/multi-chip data parallelism, and optional Google Drive `.npy` token shard caching. Supports both exact PyTorch-matched `micro` and 256-MXU-aligned `v6e_micro` presets. Zero PyTorch import required on TPU.
- **PyTorch / GPU Runner (A100 / L4 / H100 / T4):** https://colab.research.google.com/github/C4BRA/UltraTerminum/blob/main/notebooks/01_continuum4_v4_colab_runner.ipynb
- *Archived v3 GPU notebook preserved at `notebooks/00_continuum4_colab_runner.ipynb` for reproducibility.*

### Recommended v4 Run Order (NVIDIA L4 GPU, 24 GB)

**Run Gate 1 first (Cells 4 → 5 → 6, ~2.0–2.5 CU total) and evaluate before running Cells 7–10:**

| Cell | Script | What It Tests | Key Gate / Decision |
| :---: | :--- | :--- | :--- |
| **4** | `experiments/exp0_speed_check.py` | **30s Speed & `grouped_mm` Audit (`B=32, T=512`)** | Verifies **`10/10` `grouped_mm`** on both baselines + FlashAttention `C4v4` |
| **5** | `experiments/exp6_v4_fineweb_backbone_showdown.py` | **`FineWeb-Edu` Pruned Backbone & World-`R²` Showdown** (strictly non-overlapping single-pass) | Does `C4v4` stay `≤ +2%` PPL of `Transformer-MoE` & `KDA-MoE` on web text? Is `world_r2_h1 > 0.10`? Does `LaneSplit` preserve encoder rank? |
| **6** | `experiments/exp7_v4_mhc_ablation_lm.py` | **`KDA`, `mHC` & Looped Depth (`K=1/2/4`) Attribution on `FineWeb-Edu`** | Isolates exact PPL & `tok/s` gain of `KDA`, 4-lane `mHC`, and `K=2/4` looping |
| **7** | `experiments/exp2_testB_mhc_depth_buckets.py` | **Aux-Loss-Free Multi-Hop Reasoning (`B=256`)** | 1-seed fast screen (`42`); expand to `42,43,44` only if `Uniform-4` clears `> 50%` on 2–4 hop |
| **8** | `experiments/exp3_testC_ulacet_long_context.py` | **Aux-Loss-Free Single-Query RULER (`B=64`)** | Includes `FullTarget-DeepWrite`; keep `uLaCET` only if `sq_x >= 40%` when `FullAttn >= 70%` |
| **9** | `experiments/exp5_killtest_hnet_engram_ablation.py` | *(Optional)* **Raw UTF-8 Byte-Mode `H-Net` BPB (`--byte-mode`)** | Only remaining regime where `H-Net` has published backing |
| **10** | `experiments/exp4_four_pillar_showdown.py` | **Final Integration Showdown (`--use-v4-defaults`)** | Run only with surviving components from Cells 5–8 |

---

## Local Verification (CPU / Low-RAM Safe)

```bash
OMP_NUM_THREADS=2 C4_DEVICE=cpu .venv/bin/pytest -v
```

**24 unit & regression tests (~4.5s, ~420 MB peak RSS on `c4_tiny`):**
- Epps-Pulley `SIGReg` + `Weak-SIGReg` isotropy, capped `max_ep_samples` VRAM safety, rank-8 subspace penalty
- Multiplicative `Sinkhorn-Knopp` Birkhoff bounds ($\|P\|_2 \le 1$) and zero-copy `IterAdaLN` slice equivalence
- Chunkwise WY `KDA` exact match to recurrent `KDA` (4D fast path + checkpointed 5D fallback)
- BF16 `autocast` forward/backward + diagnostics safety + `AuxLossFreeMoE` stacked-weight equivalence
- Strict causality (zero future leakage) across Phases 1–3, baselines, `fixed_stride`, `none`, `codec_all_attn`, `fast_deep_write`
- Zero-sync verification (`0` syncs in `none` & `fixed_stride` modes; `<= 1` in `hnet` mode)
- Normalized `world_r2` calibration (`~1.0` exact, `~0.0` mean) & `LaneSplit` encoder rank diagnostics
- Strictly non-overlapping single-pass `RealTextBatcher` window test
- Odd `Engram` hash multipliers & single-query confound-free RULER generator (`15.234%` bag ceiling)
- Syntax compilation check of all `experiments/*.py`
