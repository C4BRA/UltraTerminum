"""Lightweight stdlib unit tests for the Cloud Batch TPU harness & €20 ALL-IN budget guard.

Zero PyTorch / zero JAX imports — safe on low-RAM laptops (<30 MB RSS).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_resumable_exp as rre
import submit_batch_tpu as sbt


def test_default_sequential_presets_fit_under_20_eur_all_in() -> None:
    """Even worst-case reservations summed across ALL 7 default presets stay <= 20.00 EUR ALL-IN."""
    total_worst = 0.0
    for name in ("shards", "exp0", "exp6", "exp7", "exp2", "exp3", "exp4"):
        p = sbt.PRESETS[name]
        rate = sbt.resolve_rate_usd(p.machine_type, p.default_provisioning, "us-east1")
        cost = sbt.compute_gross_eur(p.max_run_duration_sec, 1 + p.default_retries, rate)
        assert cost["eur_gross"] <= p.tranche_cap_eur, f"{name} exceeds its own tranche cap"
        total_worst += cost["eur_gross"]
    assert total_worst <= 20.00, f"Sum of worst-case presets = {total_worst:.2f} EUR > 20.00 EUR"


def test_budget_guard_rejects_over_20_eur_and_reconcile_releases(tmp_path: Path) -> None:
    ledger_p = tmp_path / "budget_ledger.json"
    assert sbt.main(["init-ledger", "--ledger", str(ledger_p)]) == 0

    # Dry-run exp6 should pass
    assert sbt.main(["submit", "exp6", "--ledger", str(ledger_p), "--dry-run"]) == 0

    # Simulate 17.50 EUR already spent
    ledger = json.loads(ledger_p.read_text())
    ledger["jobs"]["prior-1"] = {
        "tranche": "other",
        "ledger_state": "RECONCILED",
        "actual_gross_eur": 17.50,
        "reserved_gross_eur": 18.00,
    }
    ledger_p.write_text(json.dumps(ledger))

    # Candidate exp6 (~4.12 EUR worst-case) MUST be rejected with exit code 2
    rc = sbt.main(["submit", "exp6", "--ledger", str(ledger_p), "--dry-run"])
    assert rc == 2

    # Even --override-tranche must NOT bypass the 20.00 EUR total hard cap
    rc2 = sbt.main(["submit", "exp6", "--ledger", str(ledger_p), "--override-tranche", "--dry-run"])
    assert rc2 == 2

    # Add a reserved job, then reconcile to 60s actual runtime -> unused EUR released
    ledger["jobs"]["prior-1"]["actual_gross_eur"] = 1.00
    ledger["jobs"]["job-a"] = {
        "job_id": "job-a",
        "tranche": "tranche2_gate1_exp6",
        "rate_usd_per_hr": 0.70,
        "max_run_duration_sec": 5400,
        "max_retry_count": 2,
        "reserved_gross_eur": 4.125,
        "ledger_state": "RESERVED",
    }
    ledger_p.write_text(json.dumps(ledger))
    before = sbt.summarize_budget(json.loads(ledger_p.read_text()))
    assert before["active_reserved_gross_eur"] == pytest.approx(4.125, abs=1e-3)

    assert sbt.main(["reconcile", "job-a", "--ledger", str(ledger_p), "--elapsed-sec", "600", "--state", "SUCCEEDED"]) == 0
    after = sbt.summarize_budget(json.loads(ledger_p.read_text()))
    assert after["active_reserved_gross_eur"] == 0.0
    assert after["actual_spent_gross_eur"] < 1.25
    assert after["remaining_gross_eur"] > 18.75


def test_location_and_zone_validation() -> None:
    sbt.validate_location("ct6e-standard-1t", "us-east1", "us-east1-d")
    sbt.validate_location("ct6e-standard-1t", "us-east5", "us-east5-a")
    sbt.validate_location("e2-standard-4", "us-east1", "us-east1-b")

    # Cross-region zone violates Cloud Batch July 2026 same-region rule
    with pytest.raises(ValueError, match="must match|match job --location"):
        sbt.validate_location("ct6e-standard-1t", "us-east1", "us-east5-a")

    # Zone without Trillium v6e rejected
    with pytest.raises(ValueError, match="verified Trillium v6e zones"):
        sbt.validate_location("ct6e-standard-1t", "us-central1", "us-central1-a")


def test_rendered_batch_configs_schema_and_shared_shard() -> None:
    for name, preset in sbt.PRESETS.items():
        cfg = sbt.build_batch_job_config(
            preset=preset,
            region="us-east1",
            zone="us-east1-d",
            bucket="ultraterminum-tpu-artifacts",
            run_id=f"{name}-test",
            provisioning=preset.default_provisioning,
            max_run_duration_sec=preset.max_run_duration_sec,
            max_retry_count=preset.default_retries,
            service_account="runner@ultraterminum-tpu.iam.gserviceaccount.com",
        )
        ts = cfg["taskGroups"][0]["taskSpec"]
        assert ts["maxRunDuration"] == f"{preset.max_run_duration_sec}s"
        assert ts["volumes"][0]["gcs"]["remotePath"] == "ultraterminum-tpu-artifacts"
        assert ts["volumes"][0]["mountPath"] == "/mnt/disks/gcs"
        assert cfg["allocationPolicy"]["location"]["allowedLocations"] == ["zones/us-east1-d"]
        assert cfg["allocationPolicy"]["serviceAccount"]["email"] == "runner@ultraterminum-tpu.iam.gserviceaccount.com"
        assert cfg["logsPolicy"]["destination"] == "CLOUD_LOGGING"

        if preset.default_retries > 0:
            lp = ts["lifecyclePolicies"][0]
            assert lp["action"] == "RETRY_TASK"
            assert lp["actionCondition"]["exitCodes"] == [50001]
        else:
            assert "lifecyclePolicies" not in ts

        script = ts["runnables"][0]["script"]["text"]
        assert "CLOUDSDK_METRICS_REQUEST_ATTRIBUTION" not in script
        assert "export PATH=" in script
        assert "export HOME=" in script
        assert "export PYTHONUNBUFFERED=1" in script
        assert "export HF_HUB_DISABLE_XET=1" in script
        assert "pyarrow" in script
        assert 'PYTHON_BIN="$(command -v python3 || echo /usr/bin/python3)"' in script
        assert "python3-venv" in script
        if name in ("exp6", "exp7", "exp4"):
            assert "--train-tokens 55000000" in script
            assert sbt.SHARED_FINEWEB_SHARD in script


def test_batch_script_syntax_and_unset_path_venv(tmp_path: Path) -> None:
    """Cloud Batch runs `bash -c` without exporting PATH (CPython gh-96861); verify script handles it."""
    import os
    import subprocess

    script = sbt.build_batch_script(
        preset=sbt.PRESETS["shards"],
        repo_url=sbt.DEFAULT_REPO_URL,
        git_ref="main",
        run_id="shards-syntax-test",
    )
    chk = subprocess.run(["/bin/bash", "-n"], input=script, text=True, capture_output=True)
    assert chk.returncode == 0, chk.stderr

    # Run actual header lines from generated script + venv creation with PATH and HOME stripped.
    header_lines = [
        ln
        for ln in script.splitlines()
        if ln.startswith(("set -", "export PATH=", "export PYTHONUNBUFFERED=", "export HF_HUB_DISABLE_XET=", "free -m", "df -h"))
    ]
    venv_dir = tmp_path / "c4_venv"
    probe = "\n".join(
        header_lines
        + [
            f'export HOME="${{HOME:-{tmp_path / "c4_home"}}}"',
            'mkdir -p "$HOME"',
            'PYTHON_BIN="$(command -v python3 || echo /usr/bin/python3)"',
            'SUDO=""; if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi',
            f'"$PYTHON_BIN" -m venv --without-pip "{venv_dir}"',
            f'source "{venv_dir}/bin/activate"',
            'python -c "import os, sys; assert sys.executable and os.environ.get(\'HF_HUB_DISABLE_XET\') == \'1\'"',
        ]
    )
    clean_env = {k: v for k, v in os.environ.items() if k not in ("PATH", "HOME")}
    res = subprocess.run(["/bin/bash", "-c", probe], env=clean_env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
    assert "[batch] Host RAM:" in res.stdout
    assert "[batch] /tmp disk:" in res.stdout


def test_data_np_low_ram_streaming_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FineWeb Parquet routing, deterministic reservoir shuffle, pre-allocated int32, and generator cleanup."""
    import importlib.util
    import numpy as np

    mod_path = REPO_ROOT / "src" / "continuum4_jax" / "data_np.py"
    spec = importlib.util.spec_from_file_location("_test_data_np", mod_path)
    assert spec is not None and spec.loader is not None
    dnp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dnp)

    assert dnp._fineweb_parquet_subdir("HuggingFaceFW/fineweb-edu", "sample-10BT") == "sample/10BT"
    assert dnp._fineweb_parquet_subdir("HuggingFaceFW/fineweb-edu", "sample-100BT") == "sample/100BT"
    assert dnp._fineweb_parquet_subdir("roneneldan/TinyStories", None) is None

    # Determinism + flush completeness of reservoir shuffle
    src = [f"doc-{i:03d}" for i in range(50)]
    a = list(dnp._reservoir_shuffle_texts(iter(src), seed=42, shuffle=True, buffer_size=8))
    b = list(dnp._reservoir_shuffle_texts(iter(src), seed=42, shuffle=True, buffer_size=8))
    assert a == b and sorted(a) == src and a != src

    # Verify early break inside RealTextBatcher triggers raw Parquet generator cleanup (`finally:`)
    closed = {"flag": False}

    def fake_pq_iter(**kwargs):
        try:
            i = 0
            while True:
                yield f"sample document number {i} with educational text. "
                i += 1
        finally:
            closed["flag"] = True

    monkeypatch.setattr(dnp, "_iter_hf_parquet_texts", fake_pq_iter)
    cp = tmp_path / "fw_test.npy"
    rb = dnp.RealTextBatcher(
        dataset_name="HuggingFaceFW/fineweb-edu",
        dataset_config="sample-10BT",
        split="train",
        seq_len=16,
        seed=42,
        max_cached_tokens=512,
        byte_mode=True,
        cache_path=str(cp),
    )
    assert closed["flag"] is True, "Temp Parquet generator must be closed immediately on early stop"
    assert rb.data.shape == (512,) and rb.data.dtype == np.int32
    assert cp.exists() and np.array_equal(np.load(cp), rb.data)


def test_extract_elapsed_seconds_stockout_vs_running() -> None:
    stockout_doc = {
        "status": {
            "state": "FAILED",
            "statusEvents": [
                {"type": "STATUS_CHANGED", "description": "Job state is set from QUEUED to FAILED.", "eventTime": "2026-12-07T10:00:00Z"}
            ],
        }
    }
    st, sec = sbt.extract_elapsed_seconds_from_batch_job(stockout_doc, fallback_sec=9999)
    assert st == "FAILED" and sec == 0.0

    ok_doc = {
        "status": {
            "state": "SUCCEEDED",
            "statusEvents": [
                {"description": "RUNNING", "eventTime": "2026-12-07T10:00:00Z"},
                {"description": "SUCCEEDED", "eventTime": "2026-12-07T10:12:30Z"},
            ],
        }
    }
    st2, sec2 = sbt.extract_elapsed_seconds_from_batch_job(ok_doc, fallback_sec=9999)
    assert st2 == "SUCCEEDED" and sec2 == pytest.approx(750.0)


def test_resumable_runner_skips_completed_arms_after_preemption(tmp_path: Path) -> None:
    """Simulate Spot preemption on Arm 3 of exp4, then verify retry skips Arms 1-2 and merges all 3."""
    flag_file = tmp_path / "fail_once.flag"
    flag_file.write_text("1")
    stub = tmp_path / "stub_exp4.py"
    stub.write_text(
        f"""
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--skip-arms", default="")
p.add_argument("--out", required=True)
args, _ = p.parse_known_args()
skip = {{s for s in args.skip_arms.split(",") if s}}
all_arms = ["Baseline-Transformer-MoE", "Baseline-KDA-MoE", "Continuum-4-v4"]
ran = [a for a in all_arms if a not in skip]
assert len(ran) == 1
arm = ran[0]

log = Path({str(tmp_path / "invocations.log")!r})
with log.open("a") as f:
    f.write(arm + "\\n")

flag = Path({str(flag_file)!r})
if arm == "Continuum-4-v4" and flag.exists():
    flag.unlink()
    raise SystemExit(143)

ppls = {{"Baseline-Transformer-MoE": 10.0, "Baseline-KDA-MoE": 10.5, "Continuum-4-v4": 9.5}}
out = {{"experiment": "stub_exp4", "arms": {{arm: {{"final": {{"val_ppl": ppls[arm]}}, "avg_tok_per_sec": 100000.0}}}}}}
Path(args.out).write_text(json.dumps(out))
"""
    )
    mirror = tmp_path / "gcs_mirror"

    # Attempt 1: fails on Continuum-4-v4 after completing the 2 baselines
    rc1, m1 = rre.run_resumable(
        exp="exp4",
        work_dir=tmp_path / "attempt1",
        extra_args=[],
        mirror_dir=mirror,
        run_tag="exp4_test",
        script_override=stub,
    )
    assert rc1 == 143
    assert m1["resume_meta"]["completed_arms"] == ["Baseline-Transformer-MoE", "Baseline-KDA-MoE"]
    assert m1["resume_meta"]["missing_arms"] == ["Continuum-4-v4"]
    assert m1["resume_meta"]["complete"] is False

    # Attempt 2 (fresh local work dir, simulating brand-new Spot VM with same GCS mirror!)
    rc2, m2 = rre.run_resumable(
        exp="exp4",
        work_dir=tmp_path / "attempt2",
        extra_args=[],
        mirror_dir=mirror,
        run_tag="exp4_test",
        script_override=stub,
    )
    assert rc2 == 0
    assert m2["resume_meta"]["complete"] is True
    assert set(m2["arms"].keys()) == {"Baseline-Transformer-MoE", "Baseline-KDA-MoE", "Continuum-4-v4"}
    assert m2["verdict"]["c4v4_vs_tf_ppl_pct"] == pytest.approx(-5.0)

    # Confirm baselines were NEVER re-run on Attempt 2
    invocations = (tmp_path / "invocations.log").read_text().splitlines()
    assert invocations == [
        "Baseline-Transformer-MoE",
        "Baseline-KDA-MoE",
        "Continuum-4-v4",
        "Continuum-4-v4",
    ]


def test_prepare_shards_has_zero_jax_or_torch_imports(tmp_path: Path) -> None:
    """CPU shard-prep VM does not install jax/flax/torch; verify prepare_shards imports none of them."""
    import subprocess

    code = (
        "import sys; sys.path.insert(0, 'scripts'); import prepare_shards; "
        "bad = [m for m in ('jax', 'flax', 'optax', 'torch') if m in sys.modules]; "
        "assert not bad, f'Unexpected heavy imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    smoke = subprocess.run(
        [
            sys.executable,
            "scripts/prepare_shards.py",
            "--dataset",
            "synthetic",
            "--train-tokens",
            "2048",
            "--val-tokens",
            "512",
            "--seq-len",
            "64",
            "--cache-dir",
            str(tmp_path / "shards"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert smoke.returncode == 0, smoke.stderr
    assert (tmp_path / "shards" / "manifest_synthetic_gpt2_2048_s42.json").exists()
