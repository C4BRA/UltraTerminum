# UltraTerminum — Continuum-4 (`C4`) Experimental Suite

**Continuum-4 (`C4`)** is a falsifiable PyTorch implementation of a four-pillar experimental neural architecture combining:

1. **Multi-Timescale & Test-Time Memory (`Pillar 1`):** `Engram` $O(1)$ hashed static lookup + chunkwise WY `KDA` (channel-wise Gated DeltaNet) linear scan + **`uLaCET-MoE`** (globally shared fast-weight SwiGLU pool updated at concept chunks via 5-step **Muon** Newton-Schulz orthogonalization on Predictive Gaps $e_t$ with a diagonal **Fisher Elastic Anchor** and optional cross-depth Lane-2 write `fast_deep_write`).
2. **Hierarchical Latent Recurrence (`Pillar 2`):** 4-lane **Birkhoff-Polytope `mHC`** (`sinkhorn_knopp`, spectral norm $\le 1$) + **`IterAdaLN`** + stride-$M$ slow strategic lane + **TRM** selective-detach deep improvement supervision.
3. **Collapse-Free Latent World Models (`Pillar 3`):** **Epps-Pulley `SIGReg`** (`LeJEPA`) + **`Weak-SIGReg`** off-diagonal covariance & unit-std terms + parallel multi-horizon **`Fast LeWorldModel`** concept predictor emitting the causal **Predictive Gap** $e_t = c_t - \hat{c}^{\text{slow}}_t$ (supports both shared-concept regularization and `mHC` Lane-1 isolation `sigreg_on_world_lane`).
4. **Sparse Conditional Routing (`Pillar 4`):** **Auxiliary-Loss-Free Primal-Dual MoE** (stacked 3D weights with fused `F.grouped_mm` on CUDA SM $\ge 8.0$ BF16) + strictly causal primal-dual **Fixed-Capacity Depth Buckets** (`100% / 50% / 25% / 12.5%`) + sparse fast-weight pool routing.

---

## Quick Verification (Local CPU / Low-RAM Safe)

```bash
OMP_NUM_THREADS=2 C4_DEVICE=cpu .venv/bin/pytest -v
```

Covers (19 tests, ~4.6s, <400 MB RSS on `c4_tiny`):
- Epps-Pulley `SIGReg` + `Weak-SIGReg` isotropy, rank-8 subspace penalty, and low-rank collapse recovery
- Multiplicative `Sinkhorn-Knopp` Birkhoff-Polytope norm bounds ($\|P\|_2 \le 1$) and exact equivalence to log-space
- Overflow-free chunkwise WY `KDA` exact match to step-by-step recurrent `KDA` (4D fast path + checkpointed 5D fallback)
- BF16 `autocast` forward/backward + diagnostics safety
- 5-step `Muon` Newton-Schulz orthogonalization
- Auxiliary-loss-free primal-dual MoE load balancing & exact stacked-weight equivalence
- **Strict causality (zero future leakage)** across Phases 1–3, baselines, `fixed_stride` chunking, and `fast_deep_write`
- Zero-sync verification (`<= 1` sync in `hnet` mode, `0` syncs in `fixed_stride` mode)
- `mHC` Lane-1 split `SIGReg` + aligned `improvement_loss` gradients
- Single-query confound-free `MultiChunkRulerGenerator` alignment and exact `bag_of_values_ceiling_pct` (`15.234%`)
- Syntax check of all `experiments/*.py`

---

## Colab Proxy Experimentation Workflow (v3 Suite)

Direct Colab import URL:
https://colab.research.google.com/github/C4BRA/UltraTerminum/blob/main/notebooks/00_continuum4_colab_runner.ipynb

Recommended runtime: **NVIDIA L4 (24 GB, SM 8.9 native BF16)** for Experiments 0–5 (or **A100** for larger scaling).

1. Select **Runtime → Change runtime type → L4 GPU**.
2. Run Cells 1–3 once (GPU check + Drive mount, `git clone`/`pull`, `pip install` + `pytest -v`).
3. Run experiments in the recommended kill-test order below and paste the printed `RESULT_SUMMARY.json` block back for logging and analysis.

### Recommended Run Order & Hard Kill-Criteria

| Order | Script | What It Tests | Hard Kill / Pivot Criterion |
| :---: | :--- | :--- | :--- |
| **1** | `experiments/exp0_speed_check.py` | **Speed Check (~30s):** Post-optimization L4 `tok/s`, VRAM, and `F.grouped_mm` activation (zero HF download) | Confirms `grouped_mm` active on SM $\ge 8.0$ and expected throughput gain |
| **2** | `experiments/exp2_testB_mhc_depth_buckets.py` | **Kill-Tests B & D:** Multi-seed (`42,43,44`) 1–4 hop pointer chasing (`Loop1`, `Uniform-4`, `Random-Depth`, `Learned-MoR`, `GapBucketed-mHC`, `NoMHC`) | `GapBucketed-mHC` beats `Loop1` by $\ge +3.0$ pts, beats `Random-Depth`, and stays within $2.0$ pts of `Learned-MoR` |
| **3** | `experiments/exp3_testC_ulacet_long_context.py` | **Kill-Test C (Confound-Free):** Multi-seed RULER recall with strict **single-query** eval (`in_bag_rate`), `FullAttn-UpperBound`, and `DeepWrite` | Best `uLaCET` arm achieves single-query cross-chunk accuracy $> 22.0\%$ (above $15.23\%$ bag-of-values ceiling) AND $\ge +5.0$ pts over `NoFastMem` |
| **4** | `experiments/exp1_testA_manifold_vs_ce.py` | **Kill-Test A (v3 Sweep):** Single-pass `SIGReg` $\lambda \in \{0.01, 0.03, 0.08\}$ + `mHC` Lane-1 Split (`w=0.05`) vs. paired `NoSIGReg` & `Baseline-MoE` | Effective rank ratio $\ge 0.40$ AND `val_ppl` delta $\le +3.0\%$ vs. `C4-Phase1-NoSIGReg` |
| **5** | `experiments/exp5_killtest_hnet_engram_ablation.py` | **Kill-Test E (Tier-0 Attribution):** `NoChunk-NoEngram` vs `NoChunk+Engram` vs `FixedStride4+Engram` vs `HNet4+Engram` (BPE or `--byte-mode` BPB) | Keep `Engram` if $\le -1.0\%$ PPL vs `NoEngram`; keep `H-Net` router if $\le -1.0\%$ PPL vs zero-sync `FixedStride4` |
| **6** | `experiments/exp4_four_pillar_showdown.py` | **Full 4-Pillar Showdown:** Single-pass (25M buffer) Progressive Awakening (`P1→P2→P3`) vs. iso-active `Transformer-MoE` & `KDA-MoE` | Competitive PPL ($\le +3.0\%$ vs baseline) with `eff_rank_ratio >= 0.40`, healthy MoE CV, positive loop gain, and bounded fast state |
