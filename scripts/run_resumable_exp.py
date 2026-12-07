"""Per-arm idempotent Spot-resume wrapper for `experiments_jax/exp*.py`.

Executes one arm at a time via `--skip-arms <all other arms>`, flushing each completed
arm's JSON atomically to a local work directory AND mirroring it immediately to an
optional persistent directory (such as a Cloud Batch GCS FUSE mount `/mnt/disks/gcs/runs/<id>`).

Because every `experiments_jax` script resets batcher RNG, model RNG, and XLA caches per arm,
per-arm execution matches full-run RNG order while ensuring that a Spot preemption (exit 50001)
never discards already-finished arms.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_SCRIPTS: Dict[str, str] = {
    "exp0": "experiments_jax/exp0_tpu_speed.py",
    "exp2": "experiments_jax/exp2_multihop.py",
    "exp3": "experiments_jax/exp3_ruler.py",
    "exp4": "experiments_jax/exp4_integration_showdown.py",
    "exp6": "experiments_jax/exp6_fineweb_showdown.py",
    "exp7": "experiments_jax/exp7_mhc_depth_lm.py",
}


def _extract_flag_value(extra_args: Sequence[str], flag: str, default: str) -> str:
    for i, tok in enumerate(extra_args):
        if tok == flag and i + 1 < len(extra_args):
            return extra_args[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def resolve_arm_list(exp: str, extra_args: Sequence[str] = ()) -> List[str]:
    """Return canonical ordered arm names matching `experiments_jax/<exp>.py`."""
    if exp == "exp0":
        return [
            "Baseline-Transformer-MoE",
            "Baseline-KDA-MoE",
            "C4v4-NoChunk-K1-CE",
            "C4v4-NoChunk-K1-SIGReg",
            "C4v4-NoChunk-K2-Uniform",
            "C4v4-NoChunk-K4-Gap",
            "C4v4-NoChunk-Phase3",
        ]
    if exp == "exp6":
        sw = float(_extract_flag_value(extra_args, "--sigreg-weight", "0.03"))
        lw = float(_extract_flag_value(extra_args, "--lane-split-weight", "0.05"))
        return [
            "Baseline-Transformer-MoE",
            "Baseline-KDA-MoE",
            "C4v4-Pruned-CE",
            f"C4v4-Pruned-SIGReg-w{sw:g}",
            f"C4v4-Pruned-LaneSplit-w{lw:g}",
        ]
    if exp == "exp7":
        return [
            "C4v4-AllAttn-NoMHC-K1",
            "C4v4-KDA-NoMHC-K1",
            "C4v4-KDA-mHC-K1",
            "C4v4-KDA-mHC-K2-Uniform",
            "C4v4-KDA-mHC-K4-Gap",
        ]
    if exp == "exp2":
        return [
            "Loop1-Control",
            "C4-Uniform-4Loops",
            "C4-Random-Depth-Control",
            "C4-Learned-MoR",
            "C4-GapBucketed-mHC",
            "C4-GapBucketed-NoMHC",
        ]
    if exp == "exp3":
        return [
            "FullAttn-UpperBound",
            "C4-NoFastMem",
            "C4-uLaCET-FullTarget",
            "C4-uLaCET-FullTarget-DeepWrite",
            "C4-uLaCET-GAP",
        ]
    if exp == "exp4":
        return [
            "Baseline-Transformer-MoE",
            "Baseline-KDA-MoE",
            "Continuum-4-v4",
        ]
    raise ValueError(f"Unknown experiment key: {exp}")


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _mirror_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _pct_delta(val: float, ref: float) -> float:
    return round(100.0 * (val - ref) / max(abs(ref), 1e-6), 2)


def _interp_ppl_at_time(hist: List[Dict[str, Any]], target_sec: float) -> Optional[float]:
    pts = [(float(r["elapsed_sec"]), float(r["val_ppl"])) for r in hist if "elapsed_sec" in r and "val_ppl" in r]
    if not pts or target_sec < pts[0][0] or target_sec > pts[-1][0]:
        return None
    for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
        if t0 <= target_sec <= t1:
            if t1 <= t0:
                return round(p1, 3)
            return round(p0 + ((target_sec - t0) / (t1 - t0)) * (p1 - p0), 3)
    return round(pts[-1][1], 3)


def _recompute_verdict(exp: str, arms: Dict[str, Any], base_verdict: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base_verdict)
    if exp == "exp6" and "C4v4-Pruned-CE" in arms:
        ce = arms["C4v4-Pruned-CE"]
        ce_ppl = float(ce["final"]["val_ppl"])
        ce_tps = float(ce["avg_tok_per_sec"])
        ce_sec = float(ce["elapsed_sec"])
        out["c4v4_ce_val_ppl"] = ce_ppl
        for bname, short in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bname in arms:
                bp = float(arms[bname]["final"]["val_ppl"])
                bt = float(arms[bname]["avg_tok_per_sec"])
                bs = float(arms[bname]["elapsed_sec"])
                out[f"c4v4_ce_vs_{short}_ppl_pct"] = _pct_delta(ce_ppl, bp)
                out[f"c4v4_ce_vs_{short}_speed_ratio"] = round(ce_tps / max(bt, 1e-6), 3)
                iso_t = min(ce_sec, bs)
                out[f"iso_wallclock_c4v4_ppl_at_{short}"] = _interp_ppl_at_time(ce.get("history", []), iso_t)
                out[f"iso_wallclock_{short}_ppl"] = _interp_ppl_at_time(arms[bname].get("history", []), iso_t)
        for cand in sorted(k for k in arms if k.startswith("C4v4-Pruned-SIGReg") or k.startswith("C4v4-Pruned-LaneSplit")):
            cppl = float(arms[cand]["final"]["val_ppl"])
            out[f"{cand}_vs_ce_ppl_pct"] = _pct_delta(cppl, ce_ppl)
    elif exp == "exp7":
        pairs = [
            ("C4v4-KDA-NoMHC-K1", "C4v4-AllAttn-NoMHC-K1", "kda_vs_swa"),
            ("C4v4-KDA-mHC-K1", "C4v4-KDA-NoMHC-K1", "mhc_vs_nomhc"),
            ("C4v4-KDA-mHC-K2-Uniform", "C4v4-KDA-mHC-K1", "loop2_vs_loop1"),
            ("C4v4-KDA-mHC-K4-Gap", "C4v4-KDA-mHC-K1", "loop4gap_vs_loop1"),
        ]
        for a, b, prefix in pairs:
            if a in arms and b in arms:
                out[f"{prefix}_ppl_pct"] = _pct_delta(float(arms[a]["final"]["val_ppl"]), float(arms[b]["final"]["val_ppl"]))
                out[f"{prefix}_speed_ratio"] = round(
                    float(arms[a]["avg_tok_per_sec"]) / max(float(arms[b]["avg_tok_per_sec"]), 1e-6), 3
                )
    elif exp == "exp4" and "Continuum-4-v4" in arms:
        cf = float(arms["Continuum-4-v4"]["final"]["val_ppl"])
        out["c4v4_val_ppl"] = cf
        for bname, short in [("Baseline-Transformer-MoE", "tf"), ("Baseline-KDA-MoE", "kda")]:
            if bname in arms:
                out[f"c4v4_vs_{short}_ppl_pct"] = _pct_delta(cf, float(arms[bname]["final"]["val_ppl"]))
    return out


def merge_arm_jsons(exp: str, all_arms: Sequence[str], arm_dir: Path, run_tag: str) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    arms_out: Dict[str, Any] = {}
    completed: List[str] = []
    missing: List[str] = []
    base_verdict: Dict[str, Any] = {}

    for arm in all_arms:
        p = arm_dir / f"{run_tag}__{_safe_slug(arm)}.json"
        if not p.exists():
            missing.append(arm)
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        if not merged:
            for k in ("experiment", "hardware", "device", "config", "data_hygiene"):
                if k in payload:
                    merged[k] = payload[k]
            if isinstance(payload.get("verdict"), dict):
                base_verdict = payload["verdict"]
        arm_map = payload.get("arms", {})
        if arm in arm_map:
            arms_out[arm] = arm_map[arm]
            completed.append(arm)
        else:
            missing.append(arm)

    merged["arms"] = arms_out
    merged["resume_meta"] = {
        "exp": exp,
        "run_tag": run_tag,
        "completed_arms": completed,
        "missing_arms": missing,
        "complete": len(missing) == 0,
        "updated_unix": int(time.time()),
    }
    merged["verdict"] = _recompute_verdict(exp, arms_out, base_verdict)
    return merged


def run_resumable(
    exp: str,
    work_dir: Path,
    extra_args: Sequence[str],
    mirror_dir: Optional[Path] = None,
    run_tag: Optional[str] = None,
    only_arms: Optional[Sequence[str]] = None,
    script_override: Optional[Path] = None,
    python_exe: str = sys.executable,
) -> Tuple[int, Dict[str, Any]]:
    """Run an experiment arm-by-arm with persistent resume support."""
    all_arms = resolve_arm_list(exp, extra_args)
    target_arms = list(only_arms) if only_arms else list(all_arms)
    for a in target_arms:
        if a not in all_arms:
            raise ValueError(f"Unknown arm '{a}' for {exp}. Valid: {all_arms}")

    tag = run_tag or exp
    local_arms_dir = work_dir / "arms"
    local_arms_dir.mkdir(parents=True, exist_ok=True)
    merged_local = work_dir / f"{tag}_merged.json"
    mirror_arms_dir = (mirror_dir / "arms") if mirror_dir else None
    merged_mirror = (mirror_dir / f"{tag}_merged.json") if mirror_dir else None

    # Restore any previously persisted arm JSONs (e.g., from an earlier Spot attempt).
    if mirror_arms_dir is not None and mirror_arms_dir.exists():
        for arm in target_arms:
            fn = f"{tag}__{_safe_slug(arm)}.json"
            mp = mirror_arms_dir / fn
            lp = local_arms_dir / fn
            if mp.exists() and not lp.exists():
                shutil.copyfile(mp, lp)

    script_path = script_override if script_override is not None else (REPO_ROOT / EXPERIMENT_SCRIPTS[exp])
    if not script_path.exists():
        raise FileNotFoundError(f"Experiment script missing: {script_path}")

    # Strip caller-supplied --skip-arms / --out so wrapper controls per-arm isolation cleanly.
    cleaned: List[str] = []
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok in ("--skip-arms", "--out"):
            i += 2
            continue
        if tok.startswith("--skip-arms=") or tok.startswith("--out="):
            i += 1
            continue
        cleaned.append(tok)
        i += 1

    interrupted = {"sig": None}

    def _on_term(signum: int, _frame: Any) -> None:
        interrupted["sig"] = signum

    prev_sigterm = signal.signal(signal.SIGTERM, _on_term)
    try:
        for arm in target_arms:
            fn = f"{tag}__{_safe_slug(arm)}.json"
            lp = local_arms_dir / fn
            if lp.exists():
                try:
                    existing = json.loads(lp.read_text(encoding="utf-8"))
                    if arm in existing.get("arms", {}):
                        print(f"[resume] SKIP already-completed arm: {arm} ({lp})", flush=True)
                        continue
                except Exception:
                    lp.unlink(missing_ok=True)

            if interrupted["sig"] is not None:
                print(f"[resume] Caught signal {interrupted['sig']} before arm {arm}; flushing partial merge.", flush=True)
                break

            skip_others = ",".join(a for a in all_arms if a != arm)
            tmp_out = local_arms_dir / f".{fn}.running.{os.getpid()}.json"
            cmd = [python_exe, str(script_path), *cleaned, "--skip-arms", skip_others, "--out", str(tmp_out)]
            print(f"\n[resume] >>> Running {exp} arm={arm} <<<", flush=True)
            t0 = time.monotonic()
            proc = subprocess.run(cmd)
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                tmp_out.unlink(missing_ok=True)
                merged = merge_arm_jsons(exp, target_arms, local_arms_dir, tag)
                _write_json_atomic(merged_local, merged)
                if merged_mirror is not None:
                    _mirror_file(merged_local, merged_mirror)
                print(f"[resume] Arm {arm} failed with exit={proc.returncode} after {dt:.1f}s.", flush=True)
                return proc.returncode, merged

            if not tmp_out.exists():
                raise RuntimeError(f"Arm {arm} exited 0 but did not write {tmp_out}")
            os.replace(tmp_out, lp)
            if mirror_arms_dir is not None:
                _mirror_file(lp, mirror_arms_dir / fn)

            merged = merge_arm_jsons(exp, target_arms, local_arms_dir, tag)
            _write_json_atomic(merged_local, merged)
            if merged_mirror is not None:
                _mirror_file(merged_local, merged_mirror)
            print(
                f"[resume] Saved arm={arm} ({dt:.1f}s) | completed="
                f"{len(merged['resume_meta']['completed_arms'])}/{len(target_arms)}",
                flush=True,
            )

        merged = merge_arm_jsons(exp, target_arms, local_arms_dir, tag)
        _write_json_atomic(merged_local, merged)
        if merged_mirror is not None:
            _mirror_file(merged_local, merged_mirror)
        if interrupted["sig"] is not None:
            return 128 + int(interrupted["sig"]), merged
        return 0, merged
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-arm Spot-resumable runner for experiments_jax.")
    parser.add_argument("--exp", choices=sorted(EXPERIMENT_SCRIPTS.keys()), required=True)
    parser.add_argument("--work-dir", type=str, required=True, help="Fast local working dir for per-arm JSONs")
    parser.add_argument("--mirror-dir", type=str, default="", help="Persistent GCS FUSE dir to mirror outputs after each arm")
    parser.add_argument("--run-tag", type=str, default="", help="Filename prefix (defaults to --exp)")
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arms to execute")
    parser.add_argument("--script-override", type=str, default="", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    only_arms = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    rc, merged = run_resumable(
        exp=args.exp,
        work_dir=Path(args.work_dir),
        extra_args=extra,
        mirror_dir=(Path(args.mirror_dir) if args.mirror_dir.strip() else None),
        run_tag=(args.run_tag.strip() or args.exp),
        only_arms=only_arms,
        script_override=(Path(args.script_override) if args.script_override.strip() else None),
    )
    print(f"[resume] Done rc={rc} | complete={merged['resume_meta']['complete']}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
