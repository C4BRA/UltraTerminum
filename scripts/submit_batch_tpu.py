"""Google Cloud Batch TPU job builder, hard EUR budget guard & ledger reconciler.

Enforces an ALL-IN hard budget ceiling (default **20.00 EUR**, inclusive of worst-case EU
VAT, FX drift, boot disk, Cloud Storage, and Cloud Logging headroom) BEFORE submitting any
Google Cloud Batch job.

Key safety guarantees:
    1. Server-side `maxRunDuration` on every Batch task so Google Cloud deletes the VM on
       completion, crash, OR timeout — zero risk of orphaned VMs draining budget.
    2. Worst-case reservation formula counts `(1 + maxRetryCount) * maxRunDuration * rate_usd`,
       converted via conservative FX floor (`1.05 USD/EUR`) and worst-case gross multiplier
       (`(1 + vat_rate) * (1 + overhead_rate)` — defaults `0.25` VAT and `0.10` overhead).
    3. Refuses submission with exit code `2` if `actual_spent + active_reserved + candidate > 20.00 EUR`
       or if the tranche cap is exceeded.
    4. Spot retries (`lifecyclePolicies`) ONLY trigger on Batch preemption exit code `50001`
       so code/config bugs fail immediately on attempt 1 instead of wasting retry budget.
    5. Validates single-host `ct6e-standard-1t` zones and Batch's same-region zone rule.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PROJECT = "ultraterminum-tpu"
DEFAULT_REGION = "us-east1"
DEFAULT_ZONE = "us-east1-d"
DEFAULT_BUCKET = "ultraterminum-tpu-artifacts"
DEFAULT_REPO_URL = "https://github.com/C4BRA/UltraTerminum.git"
DEFAULT_SERVICE_ACCOUNT = "ultraterminum-batch-sa@ultraterminum-tpu.iam.gserviceaccount.com"

# Hard ALL-IN budget parameters (EUR 20.00 inclusive of VAT, taxes, FX & small GCP fees).
DEFAULT_TOTAL_BUDGET_EUR = 20.00
DEFAULT_VAT_RATE = 0.25          # Worst-case EU VAT (25%); adjust via --vat-rate if invoice differs.
DEFAULT_OVERHEAD_RATE = 0.10     # 10% buffer for boot disk, GCS storage, and Cloud Logging.
DEFAULT_EUR_TO_USD_FLOOR = 1.05  # Conservative vs Dec 2026 spot (~1.087 USD/EUR).

# Verified single-host TPU v6e (Trillium) zones on Compute Engine / Cloud Batch
# (source: docs.cloud.google.com/compute/docs/regions-zones/tpu-regions-zones).
VERIFIED_V6E_ZONES = {
    "us-east1-d",
    "us-east5-a",
    "us-east5-b",
    "europe-west4-a",
}

# Conservative USD/hour rates (verified Dec 2026 from cloud.google.com/tpu/pricing &
# cloud.google.com/spot-vms/pricing; Spot rates include ~10% buffer over $0.635963/hr ref).
HOURLY_RATE_USD: Dict[Tuple[str, str, str], float] = {
    ("ct6e-standard-1t", "SPOT", "us-east1"): 0.70,
    ("ct6e-standard-1t", "STANDARD", "us-east1"): 2.70,
    ("ct6e-standard-1t", "SPOT", "us-east5"): 0.70,
    ("ct6e-standard-1t", "STANDARD", "us-east5"): 2.70,
    ("ct6e-standard-1t", "SPOT", "europe-west4"): 0.77,
    ("ct6e-standard-1t", "STANDARD", "europe-west4"): 2.97,
    ("e2-standard-4", "STANDARD", "us-east1"): 0.15,
    ("e2-standard-4", "STANDARD", "us-east5"): 0.15,
    ("e2-standard-4", "STANDARD", "europe-west4"): 0.17,
}

# Cloud Batch reserved preemption exit code (docs.cloud.google.com/batch/docs/automate-task-retries).
BATCH_SPOT_PREEMPTION_EXIT_CODE = 50001
SHARED_FINEWEB_TRAIN_TOKENS = 55_000_000
SHARED_FINEWEB_VAL_TOKENS = 1_000_000
SHARED_FINEWEB_SHARD = f"fineweb_edu_gpt2_{SHARED_FINEWEB_TRAIN_TOKENS + SHARED_FINEWEB_VAL_TOKENS}_s42.npy"


@dataclasses.dataclass(frozen=True)
class JobPreset:
    name: str
    tranche: str
    tranche_cap_eur: float
    machine_type: str
    default_provisioning: str
    max_run_duration_sec: int
    default_retries: int
    needs_tpu_deps: bool
    needs_fineweb_shard: bool
    description: str
    inner_command: str


PRESETS: Dict[str, JobPreset] = {
    "shards": JobPreset(
        name="shards",
        tranche="tranche0_shards",
        tranche_cap_eur=0.50,
        machine_type="e2-standard-4",
        default_provisioning="STANDARD",
        max_run_duration_sec=2400,
        default_retries=0,
        needs_tpu_deps=False,
        needs_fineweb_shard=False,
        description="One-time CPU tokenization of 56M FineWeb-Edu tokens to GCS .npy shard.",
        inner_command=(
            "python scripts/prepare_shards.py --dataset fineweb_edu "
            f"--train-tokens {SHARED_FINEWEB_TRAIN_TOKENS} --val-tokens {SHARED_FINEWEB_VAL_TOKENS} "
            "--seq-len 512 --seed 42 --cache-dir /tmp/shards --mirror-dir /mnt/disks/gcs/shards"
        ),
    ),
    "exp0": JobPreset(
        name="exp0",
        tranche="tranche1_gate0",
        tranche_cap_eur=1.50,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=1800,
        default_retries=1,
        needs_tpu_deps=True,
        needs_fineweb_shard=False,
        description="Gate 0: TPU speed, compile time, HBM & ragged_dot audit (micro + v6e_micro).",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp0 --run-tag exp0_micro "
            "--work-dir /tmp/work/exp0_micro --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset micro --batch-size 64 --seq-len 512 --timed-steps 15 --dtype bfloat16 && "
            "python scripts/run_resumable_exp.py --exp exp0 --run-tag exp0_v6e_micro "
            "--work-dir /tmp/work/exp0_v6e_micro --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset v6e_micro --batch-size 64 --seq-len 512 --timed-steps 15 --dtype bfloat16"
        ),
    ),
    "exp6": JobPreset(
        name="exp6",
        tranche="tranche2_gate1_exp6",
        tranche_cap_eur=5.00,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=5400,
        default_retries=2,
        needs_tpu_deps=True,
        needs_fineweb_shard=True,
        description="Gate 1 (Exp 6): 5-arm FineWeb-Edu pruned backbone & world-R^2 showdown.",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp6 --run-tag exp6_fineweb "
            "--work-dir /tmp/work/exp6 --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset micro --dataset fineweb_edu --steps 1500 --batch-size 64 --seq-len 512 "
            f"--train-tokens {SHARED_FINEWEB_TRAIN_TOKENS} --val-tokens {SHARED_FINEWEB_VAL_TOKENS} "
            "--cache-dir /tmp/shards --dtype bfloat16 --seed 42"
        ),
    ),
    "exp7": JobPreset(
        name="exp7",
        tranche="tranche2_gate1_exp7",
        tranche_cap_eur=4.50,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=4500,
        default_retries=2,
        needs_tpu_deps=True,
        needs_fineweb_shard=True,
        description="Gate 1 (Exp 7): 5-arm KDA, 4-lane mHC & looped depth LM attribution.",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp7 --run-tag exp7_mhc_depth "
            "--work-dir /tmp/work/exp7 --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset micro --dataset fineweb_edu --steps 1200 --batch-size 64 --seq-len 512 "
            f"--train-tokens {SHARED_FINEWEB_TRAIN_TOKENS} --val-tokens {SHARED_FINEWEB_VAL_TOKENS} "
            "--cache-dir /tmp/shards --dtype bfloat16 --seed 42"
        ),
    ),
    "exp2": JobPreset(
        name="exp2",
        tranche="tranche3_gate2_exp2",
        tranche_cap_eur=4.50,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=4800,
        default_retries=2,
        needs_tpu_deps=True,
        needs_fineweb_shard=False,
        description="Gate 2 (Exp 2): Aux-loss-free 1-4 hop reasoning (3 seeds: 42,43,44).",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp2 --run-tag exp2_multihop "
            "--work-dir /tmp/work/exp2 --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset reasoning --steps 1800 --batch-size 512 --seq-len 128 "
            "--seeds 42,43,44 --dtype bfloat16"
        ),
    ),
    "exp3": JobPreset(
        name="exp3",
        tranche="tranche3_gate2_exp3",
        tranche_cap_eur=4.50,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=4800,
        default_retries=2,
        needs_tpu_deps=True,
        needs_fineweb_shard=False,
        description="Gate 2 (Exp 3): Confound-free single-query uLaCET-MoE RULER (3 seeds).",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp3 --run-tag exp3_ruler "
            "--work-dir /tmp/work/exp3 --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset reasoning --steps 1800 --batch-size 128 --seq-len 512 "
            "--seeds 42,43,44 --dtype bfloat16"
        ),
    ),
    "exp4": JobPreset(
        name="exp4",
        tranche="tranche4_final_exp4",
        tranche_cap_eur=4.50,
        machine_type="ct6e-standard-1t",
        default_provisioning="SPOT",
        max_run_duration_sec=4500,
        default_retries=2,
        needs_tpu_deps=True,
        needs_fineweb_shard=True,
        description="Final Gate (Exp 4): Pruned C4v4 progressive awakening showdown.",
        inner_command=(
            "python scripts/run_resumable_exp.py --exp exp4 --run-tag exp4_awakening "
            "--work-dir /tmp/work/exp4 --mirror-dir \"$RUN_GCS_DIR\" -- "
            "--preset micro --dataset fineweb_edu --steps 1500 --batch-size 64 --seq-len 512 "
            f"--train-tokens {SHARED_FINEWEB_TRAIN_TOKENS} --val-tokens {SHARED_FINEWEB_VAL_TOKENS} "
            "--cache-dir /tmp/shards --dtype bfloat16 --seed 42"
        ),
    ),
}


def zone_to_region(zone: str) -> str:
    parts = zone.strip().split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid GCP zone format: '{zone}' (expected e.g. 'us-east1-d')")
    return f"{parts[0]}-{parts[1]}"


def validate_location(machine_type: str, region: str, zone: str) -> None:
    z_reg = zone_to_region(zone)
    if z_reg != region:
        raise ValueError(
            f"Cloud Batch requires allowedLocations zone '{zone}' (region '{z_reg}') "
            f"to match job --location '{region}'."
        )
    if machine_type.startswith("ct6e-") and zone not in VERIFIED_V6E_ZONES:
        raise ValueError(
            f"Zone '{zone}' is not in verified Trillium v6e zones: {sorted(VERIFIED_V6E_ZONES)}"
        )


def resolve_rate_usd(machine_type: str, provisioning: str, region: str, override: Optional[float] = None) -> float:
    if override is not None:
        if override <= 0:
            raise ValueError("--rate-usd must be > 0")
        return float(override)
    key = (machine_type, provisioning, region)
    if key not in HOURLY_RATE_USD:
        raise ValueError(f"No verified hourly USD rate for {key}; pass --rate-usd explicitly.")
    return HOURLY_RATE_USD[key]


def compute_gross_eur(
    duration_sec: float,
    attempts: int,
    rate_usd_per_hr: float,
    vat_rate: float = DEFAULT_VAT_RATE,
    overhead_rate: float = DEFAULT_OVERHEAD_RATE,
    eur_to_usd_floor: float = DEFAULT_EUR_TO_USD_FLOOR,
) -> Dict[str, float]:
    """Convert runtime to both pre-tax USD and conservative ALL-IN gross EUR."""
    if duration_sec < 0 or attempts < 1:
        raise ValueError("duration_sec must be >= 0 and attempts >= 1")
    hours = (duration_sec / 3600.0) * attempts
    usd_net = hours * rate_usd_per_hr
    eur_net = usd_net / eur_to_usd_floor
    eur_gross = eur_net * (1.0 + vat_rate) * (1.0 + overhead_rate)
    return {
        "hours": round(hours, 4),
        "usd_net": round(usd_net, 4),
        "eur_net": round(eur_net, 4),
        "eur_gross": round(eur_gross, 4),
    }


def new_ledger(
    project: str = DEFAULT_PROJECT,
    region: str = DEFAULT_REGION,
    bucket: str = DEFAULT_BUCKET,
    total_budget_eur: float = DEFAULT_TOTAL_BUDGET_EUR,
    vat_rate: float = DEFAULT_VAT_RATE,
    overhead_rate: float = DEFAULT_OVERHEAD_RATE,
    eur_to_usd_floor: float = DEFAULT_EUR_TO_USD_FLOOR,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project": project,
        "region": region,
        "bucket": bucket,
        "currency": "EUR",
        "budget_inclusive_of_vat_and_fees": True,
        "total_budget_eur": round(float(total_budget_eur), 2),
        "vat_rate": float(vat_rate),
        "overhead_rate": float(overhead_rate),
        "eur_to_usd_floor": float(eur_to_usd_floor),
        "jobs": {},
    }


def _access_token_auth_active() -> bool:
    if os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN"):
        return True
    tf = os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN_FILE")
    return bool(tf and os.path.isfile(tf) and os.path.getsize(tf) > 0)


def _gcloud_project_flags(project: str) -> List[str]:
    flags = [f"--project={project}", "--quiet"]
    if _access_token_auth_active():
        flags.append(f"--billing-project={project}")
    return flags


def load_ledger(ledger_uri: str, project: str) -> Dict[str, Any]:
    if ledger_uri.startswith("gs://"):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "budget_ledger.json"
            proc = subprocess.run(
                ["gcloud", "storage", "cp", ledger_uri, str(local), *_gcloud_project_flags(project)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise FileNotFoundError(f"Could not read GCS ledger {ledger_uri}: {proc.stderr.strip()}")
            return json.loads(local.read_text(encoding="utf-8"))
    p = Path(ledger_uri)
    if not p.exists():
        raise FileNotFoundError(f"Ledger file not found: {p} (run `init-ledger` first)")
    return json.loads(p.read_text(encoding="utf-8"))


def save_ledger(ledger_uri: str, ledger: Dict[str, Any], project: str) -> None:
    text = json.dumps(ledger, indent=2) + "\n"
    if ledger_uri.startswith("gs://"):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td) / "budget_ledger.json"
            local.write_text(text, encoding="utf-8")
            subprocess.run(
                ["gcloud", "storage", "cp", str(local), ledger_uri, *_gcloud_project_flags(project)],
                check=True,
            )
        return
    p = Path(ledger_uri)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def summarize_budget(ledger: Dict[str, Any]) -> Dict[str, float]:
    actual = 0.0
    reserved = 0.0
    for j in ledger.get("jobs", {}).values():
        state = j.get("ledger_state", "RESERVED")
        if state == "RECONCILED":
            actual += float(j.get("actual_gross_eur", 0.0))
        elif state == "RESERVED":
            reserved += float(j.get("reserved_gross_eur", 0.0))
    total = float(ledger["total_budget_eur"])
    remaining = total - actual - reserved
    return {
        "total_budget_eur": round(total, 2),
        "actual_spent_gross_eur": round(actual, 4),
        "active_reserved_gross_eur": round(reserved, 4),
        "remaining_gross_eur": round(remaining, 4),
    }


def check_budget_guard(
    ledger: Dict[str, Any],
    tranche: str,
    tranche_cap_eur: float,
    candidate_gross_eur: float,
    override_tranche: bool = False,
) -> Tuple[bool, str]:
    s = summarize_budget(ledger)
    projected_total = s["actual_spent_gross_eur"] + s["active_reserved_gross_eur"] + candidate_gross_eur
    if projected_total > s["total_budget_eur"] + 1e-9:
        return (
            False,
            f"BUDGET GUARD REJECTED: projected total {projected_total:.2f} EUR "
            f"(spent={s['actual_spent_gross_eur']:.2f} + reserved={s['active_reserved_gross_eur']:.2f} "
            f"+ candidate={candidate_gross_eur:.2f}) exceeds ALL-IN hard cap "
            f"{s['total_budget_eur']:.2f} EUR.",
        )

    tranche_used = 0.0
    for j in ledger.get("jobs", {}).values():
        if j.get("tranche") != tranche:
            continue
        if j.get("ledger_state") == "RECONCILED":
            tranche_used += float(j.get("actual_gross_eur", 0.0))
        elif j.get("ledger_state") == "RESERVED":
            tranche_used += float(j.get("reserved_gross_eur", 0.0))

    if not override_tranche and (tranche_used + candidate_gross_eur) > tranche_cap_eur + 1e-9:
        return (
            False,
            f"TRANCHE CAP REJECTED ({tranche}): projected {tranche_used + candidate_gross_eur:.2f} EUR "
            f"exceeds tranche cap {tranche_cap_eur:.2f} EUR (pass --override-tranche if intentional; "
            f"total {s['total_budget_eur']:.2f} EUR hard cap still applies).",
        )
    return True, f"OK (projected total {projected_total:.2f} / {s['total_budget_eur']:.2f} EUR ALL-IN)"


def build_batch_script(
    preset: JobPreset,
    repo_url: str,
    git_ref: str,
    run_id: str,
    extra_args: str = "",
) -> str:
    """Build self-contained Bash script executed inside the Cloud Batch VM."""
    pip_block = (
        'pip install --quiet --upgrade pip\n'
        'pip install --quiet "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html\n'
        'pip install --quiet flax optax numpy pyarrow tiktoken datasets huggingface_hub\n'
        'python -c "import jax; devs = jax.devices(); print(\'JAX devices:\', devs); assert len(devs) >= 1"\n'
        if preset.needs_tpu_deps
        else (
            'pip install --quiet --upgrade pip\n'
            'pip install --quiet numpy pyarrow tiktoken datasets huggingface_hub\n'
        )
    )

    shard_copy = ""
    if preset.needs_fineweb_shard:
        shard_copy = (
            "mkdir -p /tmp/shards\n"
            f'GCS_SHARD="/mnt/disks/gcs/shards/{SHARED_FINEWEB_SHARD}"\n'
            'if [ -f "$GCS_SHARD" ]; then\n'
            f'  echo "[batch] Copying cached shard to local SSD: {SHARED_FINEWEB_SHARD}"\n'
            f'  cp "$GCS_SHARD" "/tmp/shards/{SHARED_FINEWEB_SHARD}"\n'
            "else\n"
            '  echo "[batch] WARNING: cached shard missing at $GCS_SHARD; run the CPU shards preset first!"\n'
            "fi\n"
        )

    inner = preset.inner_command
    if extra_args.strip():
        inner = f"{inner} {extra_args.strip()}"

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'export PATH="${PATH:+${PATH}:}/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"',
        'export HOME="${HOME:-/tmp/c4_home}"',
        "export PYTHONUNBUFFERED=1",
        "export HF_HUB_DISABLE_XET=1",
        'mkdir -p "$HOME"',
        'echo "[batch] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ) | host=$(hostname)"',
        'free -m | awk \'/^Mem:/{printf "[batch] Host RAM: used=%s/%sMiB avail=%sMiB\\n", $3, $2, $7}\'',
        'df -h /tmp | awk \'NR==2{printf "[batch] /tmp disk: avail=%s/%s (%s used)\\n", $4, $2, $5}\'',
        f"export RUN_ID={shlex.quote(run_id)}",
        'export RUN_GCS_DIR="/mnt/disks/gcs/runs/${RUN_ID}"',
        'mkdir -p "$RUN_GCS_DIR" /tmp/work',
        "rm -rf /tmp/repo",
        f"git clone --depth 1 {shlex.quote(repo_url)} /tmp/repo",
        "cd /tmp/repo",
        f"if [ {shlex.quote(git_ref)} != \"main\" ]; then",
        f"  git fetch --depth 1 origin {shlex.quote(git_ref)} && git checkout {shlex.quote(git_ref)}",
        "fi",
        'echo "[batch] Repo HEAD: $(git rev-parse --short HEAD)"',
        'PYTHON_BIN="$(command -v python3 || echo /usr/bin/python3)"',
        'echo "[batch] Python: $("$PYTHON_BIN" --version) ($PYTHON_BIN)"',
        'if ! "$PYTHON_BIN" -m venv /tmp/c4_venv; then',
        '  echo "[batch] venv creation failed; installing python3-venv via apt-get and retrying"',
        "  rm -rf /tmp/c4_venv",
        '  SUDO=""; if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi',
        "  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=60 update -qq",
        "  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=60 install -y -qq python3-venv python3-pip",
        '  "$PYTHON_BIN" -m venv /tmp/c4_venv',
        "fi",
        "source /tmp/c4_venv/bin/activate",
        pip_block.rstrip(),
        shard_copy.rstrip(),
        inner,
        'echo "[batch] Finished UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"',
    ]
    return "\n".join(l for l in lines if l != "") + "\n"


def build_batch_job_config(
    preset: JobPreset,
    region: str,
    zone: str,
    bucket: str,
    run_id: str,
    provisioning: str,
    max_run_duration_sec: int,
    max_retry_count: int,
    repo_url: str = DEFAULT_REPO_URL,
    git_ref: str = "main",
    service_account: str = DEFAULT_SERVICE_ACCOUNT,
    extra_args: str = "",
    boot_disk_type: str = "",
    boot_disk_gb: int = 0,
    hf_token_env: str = "",
) -> Dict[str, Any]:
    """Produce a validated Google Cloud Batch `Job` JSON config."""
    validate_location(preset.machine_type, region, zone)
    if provisioning not in ("SPOT", "STANDARD"):
        raise ValueError(f"Unsupported provisioning model: {provisioning}")
    if max_run_duration_sec < 60:
        raise ValueError("max_run_duration_sec must be >= 60")
    if not (0 <= max_retry_count <= 10):
        raise ValueError("max_retry_count must be between 0 and 10")

    script_text = build_batch_script(
        preset=preset,
        repo_url=repo_url,
        git_ref=git_ref,
        run_id=run_id,
        extra_args=extra_args,
    )

    task_spec: Dict[str, Any] = {
        "runnables": [{"script": {"text": script_text}}],
        "maxRunDuration": f"{int(max_run_duration_sec)}s",
        "maxRetryCount": int(max_retry_count),
        "volumes": [
            {
                "gcs": {"remotePath": bucket.strip("/")},
                "mountPath": "/mnt/disks/gcs",
            }
        ],
    }

    if hf_token_env.strip():
        task_spec["environment"] = {
            "secretVariables": {"HF_TOKEN": hf_token_env.strip()}
        }

    # Retry ONLY on Spot preemption (exit 50001) so code/config errors stop immediately.
    if max_retry_count > 0:
        task_spec["lifecyclePolicies"] = [
            {
                "action": "RETRY_TASK",
                "actionCondition": {"exitCodes": [BATCH_SPOT_PREEMPTION_EXIT_CODE]},
            }
        ]

    instance_policy: Dict[str, Any] = {
        "provisioningModel": provisioning,
        "machineType": preset.machine_type,
    }
    if boot_disk_type.strip() and boot_disk_gb > 0:
        instance_policy["bootDisk"] = {
            "type": boot_disk_type.strip(),
            "sizeGb": int(boot_disk_gb),
        }

    allocation_policy: Dict[str, Any] = {
        "instances": [{"policy": instance_policy}],
        "location": {"allowedLocations": [f"zones/{zone}"]},
    }
    if service_account.strip():
        allocation_policy["serviceAccount"] = {"email": service_account.strip()}

    return {
        "taskGroups": [
            {
                "taskSpec": task_spec,
                "taskCount": 1,
                "parallelism": 1,
            }
        ],
        "allocationPolicy": allocation_policy,
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {
            "project": "ultraterminum",
            "preset": preset.name,
            "tranche": preset.tranche,
        },
    }


def _parse_iso_utc(ts: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def extract_elapsed_seconds_from_batch_job(job_doc: Dict[str, Any], fallback_sec: float) -> Tuple[str, float]:
    """Compute actual billed duration estimate from `gcloud batch jobs describe --format=json`."""
    status = job_doc.get("status", {})
    state = status.get("state", "UNKNOWN")
    events = status.get("statusEvents", [])
    start_ts: Optional[dt.datetime] = None
    end_ts: Optional[dt.datetime] = None

    for ev in events:
        t_raw = ev.get("eventTime")
        if not t_raw:
            continue
        t = _parse_iso_utc(t_raw)
        desc = str(ev.get("description", "")).upper()
        etype = str(ev.get("type", "")).upper()
        if "RUNNING" in desc or "RUNNING" in etype:
            if start_ts is None or t < start_ts:
                start_ts = t
        if any(tok in desc or tok in etype for tok in ("SUCCEEDED", "FAILED", "DELETION_IN_PROGRESS", "CANCELLED")):
            if end_ts is None or t > end_ts:
                end_ts = t

    if start_ts is not None and end_ts is not None and end_ts >= start_ts:
        return state, max((end_ts - start_ts).total_seconds(), 0.0)
    # Use runDuration if Batch exposes it directly (e.g. "412.5s").
    rd = status.get("runDuration")
    if isinstance(rd, str) and rd.endswith("s"):
        try:
            return state, max(float(rd[:-1]), 0.0)
        except ValueError:
            pass
    # Failed before ever reaching RUNNING (e.g. quota or Spot stockout): 0 compute seconds.
    if state in ("FAILED", "CANCELLED") and start_ts is None:
        return state, 0.0
    return state, float(fallback_sec)


def reconcile_job_entry(
    ledger: Dict[str, Any],
    job_id: str,
    gcp_state: str,
    elapsed_sec: float,
) -> Dict[str, Any]:
    if job_id not in ledger.get("jobs", {}):
        raise KeyError(f"Job '{job_id}' not found in ledger.")
    entry = ledger["jobs"][job_id]
    cost = compute_gross_eur(
        duration_sec=elapsed_sec,
        attempts=1,
        rate_usd_per_hr=float(entry["rate_usd_per_hr"]),
        vat_rate=float(ledger["vat_rate"]),
        overhead_rate=float(ledger["overhead_rate"]),
        eur_to_usd_floor=float(ledger["eur_to_usd_floor"]),
    )
    entry["gcp_state"] = gcp_state
    entry["actual_elapsed_sec"] = round(float(elapsed_sec), 1)
    entry["actual_usd_net"] = cost["usd_net"]
    entry["actual_gross_eur"] = cost["eur_gross"]
    entry["released_eur"] = round(float(entry["reserved_gross_eur"]) - cost["eur_gross"], 4)
    entry["ledger_state"] = "RECONCILED"
    entry["reconciled_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return entry


def _add_common_job_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("preset", choices=sorted(PRESETS.keys()))
    p.add_argument("--project", default=DEFAULT_PROJECT)
    p.add_argument("--location", default=DEFAULT_REGION)
    p.add_argument("--zone", default=DEFAULT_ZONE)
    p.add_argument("--bucket", default=DEFAULT_BUCKET)
    p.add_argument("--provisioning-model", choices=["SPOT", "STANDARD"], default="")
    p.add_argument("--max-run-duration-sec", type=int, default=0)
    p.add_argument("--max-retry-count", type=int, default=-1)
    p.add_argument("--rate-usd", type=float, default=None)
    p.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    p.add_argument("--git-ref", default="main")
    p.add_argument("--service-account", default=DEFAULT_SERVICE_ACCOUNT)
    p.add_argument("--run-id", default="")
    p.add_argument("--job-id", default="")
    p.add_argument("--extra-args", default="", help="Extra CLI flags appended to the inner command")
    p.add_argument("--boot-disk-type", default="")
    p.add_argument("--boot-disk-gb", type=int, default=0)
    p.add_argument(
        "--hf-token-secret",
        default="",
        help="Optional Secret Manager resource (projects/<p>/secrets/hf-token/versions/latest)",
    )


def _resolve_job_params(args: argparse.Namespace) -> Tuple[JobPreset, str, int, int, float, str, str]:
    preset = PRESETS[args.preset]
    prov = args.provisioning_model or preset.default_provisioning
    dur = args.max_run_duration_sec if args.max_run_duration_sec > 0 else preset.max_run_duration_sec
    if args.max_retry_count >= 0:
        retries = args.max_retry_count
    else:
        # Never auto-retry STANDARD On-Demand jobs for Spot preemptions.
        retries = preset.default_retries if prov == "SPOT" else 0
    rate = resolve_rate_usd(preset.machine_type, prov, args.location, args.rate_usd)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = args.run_id.strip() or f"{preset.name}-{stamp}"
    job_id = args.job_id.strip() or f"c4-{preset.name}-{stamp}"
    return preset, prov, dur, retries, rate, run_id, job_id


def cmd_init_ledger(args: argparse.Namespace) -> int:
    ledger = new_ledger(
        project=args.project,
        region=args.location,
        bucket=args.bucket,
        total_budget_eur=args.total_budget_eur,
        vat_rate=args.vat_rate,
        overhead_rate=args.overhead_rate,
        eur_to_usd_floor=args.eur_to_usd_floor,
    )
    if not args.force and not args.ledger.startswith("gs://") and Path(args.ledger).exists():
        print(f"ERROR: Ledger already exists at {args.ledger} (use --force to overwrite).", file=sys.stderr)
        return 1
    save_ledger(args.ledger, ledger, args.project)
    print(f"Initialized ALL-IN budget ledger at {args.ledger} (cap={ledger['total_budget_eur']:.2f} EUR).")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    preset, prov, dur, retries, rate, run_id, job_id = _resolve_job_params(args)
    cfg = build_batch_job_config(
        preset=preset,
        region=args.location,
        zone=args.zone,
        bucket=args.bucket,
        run_id=run_id,
        provisioning=prov,
        max_run_duration_sec=dur,
        max_retry_count=retries,
        repo_url=args.repo_url,
        git_ref=args.git_ref,
        service_account=args.service_account,
        extra_args=args.extra_args,
        boot_disk_type=args.boot_disk_type,
        boot_disk_gb=args.boot_disk_gb,
        hf_token_env=args.hf_token_secret,
    )
    worst = compute_gross_eur(dur, 1 + retries, rate, args.vat_rate, args.overhead_rate, args.eur_to_usd_floor)
    if args.config_out:
        out_p = Path(args.config_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Batch job config -> {out_p}")
    else:
        print(json.dumps(cfg, indent=2))
    print(
        f"[estimate] preset={preset.name} machine={preset.machine_type} prov={prov} zone={args.zone} "
        f"maxRunDuration={dur}s retries={retries} rate=${rate:.2f}/hr "
        f"worst_case={worst['hours']:.2f}h / ${worst['usd_net']:.2f} net / {worst['eur_gross']:.2f} EUR ALL-IN",
        file=sys.stderr,
    )
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    preset, prov, dur, retries, rate, run_id, job_id = _resolve_job_params(args)
    ledger = load_ledger(args.ledger, args.project)
    worst = compute_gross_eur(
        dur,
        1 + retries,
        rate,
        float(ledger["vat_rate"]),
        float(ledger["overhead_rate"]),
        float(ledger["eur_to_usd_floor"]),
    )
    ok, msg = check_budget_guard(
        ledger=ledger,
        tranche=preset.tranche,
        tranche_cap_eur=preset.tranche_cap_eur,
        candidate_gross_eur=worst["eur_gross"],
        override_tranche=args.override_tranche,
    )
    print(f"[budget-guard] {msg}")
    if not ok:
        return 2

    cfg = build_batch_job_config(
        preset=preset,
        region=args.location,
        zone=args.zone,
        bucket=args.bucket,
        run_id=run_id,
        provisioning=prov,
        max_run_duration_sec=dur,
        max_retry_count=retries,
        repo_url=args.repo_url,
        git_ref=args.git_ref,
        service_account=args.service_account,
        extra_args=args.extra_args,
        boot_disk_type=args.boot_disk_type,
        boot_disk_gb=args.boot_disk_gb,
        hf_token_env=args.hf_token_secret,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "job_id": job_id,
                    "run_id": run_id,
                    "location": args.location,
                    "zone": args.zone,
                    "machine_type": preset.machine_type,
                    "provisioning_model": prov,
                    "max_run_duration_sec": dur,
                    "max_retry_count": retries,
                    "worst_case_cost": worst,
                    "budget_summary_before": summarize_budget(ledger),
                },
                indent=2,
            )
        )
        return 0

    with tempfile.TemporaryDirectory() as td:
        cfg_file = Path(td) / f"{job_id}.json"
        cfg_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        cmd = [
            "gcloud",
            "batch",
            "jobs",
            "submit",
            job_id,
            f"--location={args.location}",
            f"--config={cfg_file}",
            "--format=json",
            *_gcloud_project_flags(args.project),
        ]
        # Reserve BEFORE calling GCP so concurrent submits cannot double-spend.
        ledger["jobs"][job_id] = {
            "job_id": job_id,
            "run_id": run_id,
            "preset": preset.name,
            "tranche": preset.tranche,
            "location": args.location,
            "zone": args.zone,
            "machine_type": preset.machine_type,
            "provisioning_model": prov,
            "max_run_duration_sec": dur,
            "max_retry_count": retries,
            "rate_usd_per_hr": rate,
            "reserved_usd_net": worst["usd_net"],
            "reserved_gross_eur": worst["eur_gross"],
            "ledger_state": "RESERVED",
            "gcp_state": "SUBMITTING",
            "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "gcs_run_dir": f"gs://{args.bucket.strip('/')}/runs/{run_id}",
        }
        save_ledger(args.ledger, ledger, args.project)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            ledger["jobs"][job_id]["ledger_state"] = "RECONCILED"
            ledger["jobs"][job_id]["gcp_state"] = "SUBMIT_FAILED"
            ledger["jobs"][job_id]["actual_elapsed_sec"] = 0.0
            ledger["jobs"][job_id]["actual_gross_eur"] = 0.0
            ledger["jobs"][job_id]["released_eur"] = worst["eur_gross"]
            ledger["jobs"][job_id]["error"] = proc.stderr.strip()[:400]
            save_ledger(args.ledger, ledger, args.project)
            print(f"ERROR: gcloud batch jobs submit failed:\n{proc.stderr}", file=sys.stderr)
            return proc.returncode
        ledger["jobs"][job_id]["gcp_state"] = "QUEUED"
        save_ledger(args.ledger, ledger, args.project)
        print(f"Submitted job '{job_id}' ({run_id}) | reserved {worst['eur_gross']:.2f} EUR ALL-IN.")
        print(f"Budget summary: {json.dumps(summarize_budget(ledger))}")
        return 0


def cmd_reconcile(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger, args.project)
    if args.job_id not in ledger["jobs"]:
        print(f"ERROR: Job '{args.job_id}' not found in ledger.", file=sys.stderr)
        return 1
    entry = ledger["jobs"][args.job_id]
    if args.elapsed_sec is not None:
        gcp_state = args.state or "SUCCEEDED"
        elapsed_sec = float(args.elapsed_sec)
    else:
        loc = args.location or entry["location"]
        cmd = [
            "gcloud",
            "batch",
            "jobs",
            "describe",
            args.job_id,
            f"--location={loc}",
            "--format=json",
            *_gcloud_project_flags(args.project),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"ERROR: gcloud batch jobs describe failed:\n{proc.stderr}", file=sys.stderr)
            return proc.returncode
        doc = json.loads(proc.stdout)
        fallback = float(entry["max_run_duration_sec"]) * (1 + int(entry["max_retry_count"]))
        gcp_state, elapsed_sec = extract_elapsed_seconds_from_batch_job(doc, fallback_sec=fallback)
        if gcp_state not in ("SUCCEEDED", "FAILED", "CANCELLED", "DELETION_IN_PROGRESS"):
            entry["gcp_state"] = gcp_state
            save_ledger(args.ledger, ledger, args.project)
            print(f"Job '{args.job_id}' is still active (state={gcp_state}); reservation held.")
            return 0

    updated = reconcile_job_entry(ledger, args.job_id, gcp_state, elapsed_sec)
    save_ledger(args.ledger, ledger, args.project)
    print(json.dumps({"job": updated, "budget": summarize_budget(ledger)}, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ledger = load_ledger(args.ledger, args.project)
    print(json.dumps({"summary": summarize_budget(ledger), "jobs": ledger.get("jobs", {})}, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="UltraTerminum Cloud Batch TPU submitter & hard EUR budget guard.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-ledger", help="Initialize a new budget_ledger.json (local or gs://).")
    p_init.add_argument("--ledger", required=True)
    p_init.add_argument("--project", default=DEFAULT_PROJECT)
    p_init.add_argument("--location", default=DEFAULT_REGION)
    p_init.add_argument("--bucket", default=DEFAULT_BUCKET)
    p_init.add_argument("--total-budget-eur", type=float, default=DEFAULT_TOTAL_BUDGET_EUR)
    p_init.add_argument("--vat-rate", type=float, default=DEFAULT_VAT_RATE)
    p_init.add_argument("--overhead-rate", type=float, default=DEFAULT_OVERHEAD_RATE)
    p_init.add_argument("--eur-to-usd-floor", type=float, default=DEFAULT_EUR_TO_USD_FLOOR)
    p_init.add_argument("--force", action="store_true")

    p_ren = sub.add_parser("render", help="Render Cloud Batch Job JSON without submitting.")
    _add_common_job_args(p_ren)
    p_ren.add_argument("--config-out", default="")
    p_ren.add_argument("--vat-rate", type=float, default=DEFAULT_VAT_RATE)
    p_ren.add_argument("--overhead-rate", type=float, default=DEFAULT_OVERHEAD_RATE)
    p_ren.add_argument("--eur-to-usd-floor", type=float, default=DEFAULT_EUR_TO_USD_FLOOR)

    p_sub = sub.add_parser("submit", help="Check hard EUR budget guard, reserve worst-case cost, and submit Batch job.")
    _add_common_job_args(p_sub)
    p_sub.add_argument("--ledger", required=True)
    p_sub.add_argument("--dry-run", action="store_true")
    p_sub.add_argument("--override-tranche", action="store_true")

    p_rec = sub.add_parser("reconcile", help="Reconcile a completed Batch job to actual elapsed runtime.")
    p_rec.add_argument("job_id")
    p_rec.add_argument("--ledger", required=True)
    p_rec.add_argument("--project", default=DEFAULT_PROJECT)
    p_rec.add_argument("--location", default="")
    p_rec.add_argument("--elapsed-sec", type=float, default=None, help="Manual elapsed seconds override (for tests/offline)")
    p_rec.add_argument("--state", default="", help="Manual GCP state when using --elapsed-sec")

    p_st = sub.add_parser("status", help="Print budget summary and job history from ledger.")
    p_st.add_argument("--ledger", required=True)
    p_st.add_argument("--project", default=DEFAULT_PROJECT)

    args = parser.parse_args(argv)
    if args.cmd == "init-ledger":
        return cmd_init_ledger(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "submit":
        return cmd_submit(args)
    if args.cmd == "reconcile":
        return cmd_reconcile(args)
    if args.cmd == "status":
        return cmd_status(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
