# UltraTerminum — Continuum-4 (`C4`) Experimental Suite

**Continuum-4 (`C4`)** is a falsifiable, hardware-aligned PyTorch implementation of a four-pillar brain-like neural architecture unifying:

1. **Multi-Timescale & Test-Time Memory (`Pillar 1`):** DeepSeek `Engram` $O(1)$ hashed static lookup + `KDA` (channel-wise Gated DeltaNet) intra-chunk linear scan + **`uLaCET-MoE`** (globally shared fast-weight SwiGLU pool updated at large concept chunks via 5-step **Muon** Newton-Schulz orthogonalization on Semantic Predictive Gaps $e_t$ with a diagonal **Fisher Elastic Anchor**).
2. **Hierarchical Latent Recurrence (`Pillar 2`):** 4-lane **Birkhoff-Polytope `mHC`** (`sinkhorn_knopp`, spectral norm $\le 1$) + **`IterAdaLN`** + stride-$M$ slow strategic lane + **TRM** detached deep improvement supervision.
3. **Collapse-Free Latent World Models (`Pillar 3`):** Exact **Epps-Pulley `SIGReg`** (`LeJEPA`, zero EMA teacher / zero stop-gradients) + parallel multi-horizon **`Fast LeWorldModel`** concept predictor emitting the unified **Semantic Predictive Gap** $e_t = c_t - \hat{c}^{\text{slow}}_t$.
4. **Sparse Conditional Routing (`Pillar 4`):** **DeepSeek Auxiliary-Loss-Free Primal-Dual MoE** + strictly causal primal-dual **Fixed-Capacity Depth Buckets** (`100% / 50% / 25% / 12.5%`) + sparse fast-weight pool routing.

---

## Quick Verification (Local Mac CPU / MPS)

```bash
source .venv/bin/activate
pytest -v
```

Verifies:
- Exact Epps-Pulley `SIGReg` isotropy vs. low-rank collapse recovery
- `Sinkhorn-Knopp` doubly-stochastic Birkhoff-Polytope norm bounds ($\|P\|_2 \le 1$)
- Exact float32 match between overflow-free chunkwise WY `KDA` and step-by-step recurrent `KDA`
- 5-step `Muon` Newton-Schulz orthogonalization
- Auxiliary-loss-free primal-dual MoE load balancing
- **Strict causality (zero future leakage)** across Phases 1, 2, 3, and all baselines
- End-to-end gradient flow through every pillar including `uLaCET-MoE` fast weights

---

## Colab Proxy Experimentation Workflow (200 Compute Units)

Recommended runtime: **NVIDIA L4 (24 GB, ~1.6 CU/hr)** for Experiments 1–3, and **L4 or A100 (40/80 GB)** for Experiment 4.

1. Open `notebooks/00_continuum4_colab_runner.ipynb` in Google Colab (`Runtime → Change runtime type → L4 GPU`).
2. Either point `REPO_URL` to your pushed GitHub repository **or** upload the zipped project directory directly in Cell 2.
3. Run **Experiment 1 (Kill-Test A)** first (~15–20 min on L4, ~0.5 CU) and copy-paste the printed `RESULT_SUMMARY.json` block back to Gemini for analysis before proceeding to Experiments 2–4.

### Experiment Order & Kill Criteria

| Script | What It Tests | Kill / Pivot Criterion | Est. L4 Cost |
| :--- | :--- | :--- | :---: |
| `experiments/exp1_testA_manifold_vs_ce.py` | **Kill-Test A:** SIGReg + World Model vs. CE compatibility | Effective rank ratio $\ge 0.40$ AND perplexity delta $\le 3\%$ vs. NoSIGReg | ~0.5 CU |
| `experiments/exp2_testB_mhc_depth_buckets.py` | **Kill-Tests B & D:** 4-lane `mHC` + Predictive-Gap depth vs. Learned MoR & Loop-1 on 1–4 hop reasoning | Gap-bucketed beats Loop-1 (no dead compute) & stays competitive with Learned MoR | ~0.5 CU |
| `experiments/exp3_testC_ulacet_long_context.py` | **Kill-Test C:** `uLaCET-MoE` (GAP + Muon + Elastic) across multi-chunk RULER recall seam | Beats NoFastMem on far recall without severe chunk-boundary seam cliff | ~0.6 CU |
| `experiments/exp4_four_pillar_showdown.py` | **Full 4-Pillar Showdown:** Progressive Awakening (`P1→P2→P3`) vs. iso-active `Transformer+MoE` & `KDA+MoE` | Competitive/superior PPL with collapse-free manifold + bounded constant HBM fast state | ~1.2 CU |
