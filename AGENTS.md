# UltraTerminum (`Continuum-4`) — Autonomous Cloud Research Rules

This file is loaded automatically by Antigravity Remote Agents and local sessions.
Follow every rule below strictly, with zero hype and exact reported numbers.

## 1. Infrastructure & Hard Budget Contract

- **GCP Project:** `ultraterminum-tpu` (`303027248005`)
- **Primary Region / Zone:** `us-east1` / `us-east1-d` (`ct6e-standard-1t`, Trillium `v6e-1`, 1 chip, 32 GB HBM)
- **Backup `v6e` Zones (same USD rate):** `us-east5-a`, `us-east5-b` (`--location us-east5` must match zone region)
- **GCS Bucket:** `gs://ultraterminum-tpu-artifacts` (shards under `shards/`, results under `runs/`, ledger at `budget_ledger.json`)
- **Batch Runner Service Account (least privilege, default in `submit_batch_tpu.py`):** `ultraterminum-batch-sa@ultraterminum-tpu.iam.gserviceaccount.com` (`roles/storage.objectAdmin` scoped to bucket only, `roles/logging.logWriter`, `roles/batch.agentReporter` — never use the default Compute Engine `roles/editor` SA)
- **Hard Total Budget:** **`20.00 EUR` ALL-IN** (inclusive of VAT, taxes, FX drift, boot disks, GCS storage, and Cloud Logging).
  - Conservative conversion baked into `scripts/submit_batch_tpu.py`: `25%` VAT × `10%` overhead ÷ `1.05 USD/EUR` floor (`≈ 1.31 EUR_gross / USD_net`, ~`15.27 USD` net compute ceiling).
  - **NEVER** submit raw `gcloud compute instances create` or `gcloud compute tpus tpu-vm create` (the legacy Cloud TPU API is in maintenance mode and raw VMs risk orphan billing).
  - **ALWAYS** submit via `scripts/submit_batch_tpu.py submit <preset> --ledger gs://ultraterminum-tpu-artifacts/budget_ledger.json`.
  - **NEVER** bypass exit code `2` from the budget guard or raise `--total-budget-eur` above `20.00` without explicit user approval.
  - **ALWAYS** pass `--billing-project=ultraterminum-tpu` on project-scoped `gcloud` calls when `CLOUDSDK_AUTH_ACCESS_TOKEN` or `CLOUDSDK_AUTH_ACCESS_TOKEN_FILE` is set (`submit_batch_tpu.py` handles this automatically).

## 2. Frozen Oracle & Security Hygiene

- **`src/continuum4/` (PyTorch v4 oracle), `notebooks/00_*`, and `notebooks/01_*` are FROZEN.** Do not edit them.
- All TPU experiments live in `src/continuum4_jax/` and `experiments_jax/` (zero `torch` imports).
- Never print, log, or commit access tokens, credential files, `HF_TOKEN`, or billing keys. Put `HF_TOKEN` only in Remote Agents **Network secrets** or GCP Secret Manager (`--hf-token-secret`).
- Never mix JAX TPU `C4` arms against banked PyTorch L4 baselines. Always compare against `Baseline-Transformer-MoE` and `Baseline-KDA-MoE` run inside the same JAX TPU suite.

## 3. Hands-Off Orchestration Loop (Zero Polling Waste)

Do **not** sit in a shell sleep loop waiting for a 45-minute TPU job.

1. **Submitter turn:** Check `scripts/submit_batch_tpu.py status`, run `--dry-run` first if changing flags, submit **one** preset job (`shards` → `exp0` → `exp6` → `exp7` → `exp2` → `exp3` → `exp4`), record the job ID, and exit.
2. **Watcher turn (via `/automation` every 30–45 min):**
   - Run `scripts/submit_batch_tpu.py reconcile <job_id> --ledger gs://ultraterminum-tpu-artifacts/budget_ledger.json`.
   - If still `QUEUED` or `RUNNING`, exit immediately without changes.
   - If `FAILED` before `RUNNING` due to Spot stockout: retry **once** in `us-east5-a` (with `--location us-east5 --zone us-east5-a`), or fall back to `--provisioning-model STANDARD` **only** if `exp0` proves wall-time fits well inside the tranche cap.
   - If `FAILED` with a non-`50001` application error: **STOP**, fetch the tail of Cloud Logging for the job, diagnose, and do not re-submit in a blind loop.
   - If `SUCCEEDED`: download `<run>_merged.json` from `gs://ultraterminum-tpu-artifacts/runs/<run_id>/`, verify `resume_meta.complete == true`, log exact numbers, evaluate the Gate criteria below, and submit the next preset (or stop and write the decision summary).

## 4. Experiment Sequence & Quantitative Gate Rules

- **Tranche 0 — `shards` (CPU `e2-standard-4`, ~€0.02):** Tokenizes `FineWeb-Edu` (`55M + 1M` tokens, seed `42`) once into `gs://ultraterminum-tpu-artifacts/shards/fineweb_edu_gpt2_56000000_s42.npy`. Always keep `--train-tokens 55000000` on `exp6`, `exp7`, and `exp4` so all three hit this exact cached shard.
- **Tranche 1 — `exp0` (Gate 0, `micro` + `v6e_micro`):**
  - Confirm `ragged_dot` active, zero `NaN`s, and record `compile_sec`, steady-state `tok/s`, and HBM.
  - Recalculate real `maxRunDuration` for `exp6`/`exp7` from measured `tok/s` (+35% headroom) before submitting if slower than 60k tok/s.
  - **Stop if** `ct6e-standard-1t` quota is missing (`0` chips or `CPUS_ALL_REGIONS < 44`).
- **Tranche 2 — Gate 1 (`exp6` + `exp7`, `FineWeb-Edu` single-pass):**
  - `exp6` **Pass:** `C4v4-Pruned-CE` matches or beats `Baseline-Transformer-MoE` on `val_ppl` or iso-wall-clock PPL; `SIGReg-w0.03` / `LaneSplit-w0.05` increases `effective_rank_ratio` ≥ `1.5×` with `≤ +0.5%` PPL regression; inspect normalized `world_r2_h1` / `world_r2_mean` (> `0.05` required before claiming predictive latent dynamics).
  - `exp7` **Attribution:** Isolate exact PPL and speed deltas for `KDA` vs `SWA`, 4-lane `mHC` vs `NoMHC`, and `K=2` / `K=4` vs `K=1`. Drop any pillar that hurts *both* PPL and throughput.
- **Tranche 3 — Gate 2 (`exp2` + `exp3`, 3 seeds each, aux-loss-free):**
  - `exp2` (multi-hop 1–4 hop): Must beat uniform chance (`6.25%`) substantially and show monotonic multi-hop gain over `Loop1-Control` and `C4-Random-Depth-Control`.
  - `exp3` (confound-free single-query RULER): Must report `sq_x` and `in_bag_rate`; any `uLaCET` claim requires beating both `C4-NoFastMem` and the exact bag-of-values ceiling (`15.23%`).
- **Tranche 4 — Final Gate (`exp4`):** Run progressive awakening (`P1 → P2 → P3`) **only** with pillars that passed Gates 1–2.
- **Reserve Stop Floor:** Keep at least **`€8.00` ALL-IN** unspent after the initial Gate 0–2 campaign for user-approved scaling or architectural follow-ups.
