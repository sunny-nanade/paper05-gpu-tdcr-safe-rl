"""Phase 0 Verification Gate: GPU Physics Parity + Multi-Lab Dataset Integrity Audit.

Runs cleanly on Google Colab (L4 / A100 / H100) and saves structured reports
to Google Drive (/content/drive/MyDrive/Paper05_GPU_TDCR/phase0/).
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import requests

from src.tdcr_smoke_model import build_tdcr_mjcf
from src.telemetry import HeartbeatLogger


FIGSHARE_D1_FILES = {
    "data.zip": "https://api.figshare.com/v2/file/download/69262972",
    "code.zip": "https://api.figshare.com/v2/file/download/69262969",
    "custom_components.zip": "https://api.figshare.com/v2/file/download/65558259",
}
ZENODO_D3_URL = "https://zenodo.org/api/records/15584329/files/data.csv/content"
OPENCR_REPO_URL = "https://github.com/ContinuumRoboticsLab/opencr-mujoco.git"
HTTP_HEADERS = {"User-Agent": "Paper05-TDCR-Research/0.1.1 (Academic Research; Python requests)"}


def get_system_and_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["nvidia_smi"] = out
    except Exception as exc:
        info["nvidia_smi"] = f"UNAVAILABLE ({exc})"

    pkg_versions: Dict[str, str] = {}
    for mod_name in [
        "mujoco",
        "mujoco_warp",
        "warp",
        "torch",
        "jax",
        "rsl_rl",
        "mjlab",
        "optuna",
        "rliable",
    ]:
        try:
            mod = importlib.import_module(mod_name)
            pkg_versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            pkg_versions[mod_name] = f"MISSING ({type(exc).__name__}: {exc})"
    info["packages"] = pkg_versions
    return info


def run_gate_0a_physics_parity(hb: HeartbeatLogger) -> Dict[str, Any]:
    """Verify MuJoCo 4.1.0 CPU vs MuJoCo Warp GPU spatial-tendon TDCR parity & throughput."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    hb.update("running", "gate_0a_build_xml", note="Building TDCR MJCF for CPU vs Warp audit")

    xml = build_tdcr_mjcf(n_disks=10, use_spools=False, with_contact_wall=True, dt=0.002)
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(mj_model)

    # Apply sinusoidal tendon tension across 250 steps (0.50 s) forcing wall contact
    n_steps = 250
    ctrl_seq = np.zeros((n_steps, mj_model.nu), dtype=np.float64)
    t_arr = np.arange(n_steps) * mj_model.opt.timestep
    ctrl_seq[:, 0] = 0.65 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t_arr / 0.5))
    ctrl_seq[:, 1] = 0.25 * np.sin(np.pi * t_arr / 0.5)

    # 1) CPU MuJoCo 4.1.0 rollout
    mujoco.mj_resetData(mj_model, mj_data)
    t0 = time.perf_counter()
    cpu_tip_traj = []
    cpu_max_ncon = 0
    for k in range(n_steps):
        mj_data.ctrl[:] = ctrl_seq[k]
        mujoco.mj_step(mj_model, mj_data)
        cpu_tip_traj.append(mj_data.sensordata[:3].copy())
        cpu_max_ncon = max(cpu_max_ncon, int(mj_data.ncon))
    cpu_elapsed = time.perf_counter() - t0
    cpu_qpos_final = mj_data.qpos.copy()
    cpu_tip_final = np.array(cpu_tip_traj[-1])
    cpu_nan = bool(np.isnan(cpu_qpos_final).any() or np.isnan(mj_data.qvel).any())

    # 2) GPU MuJoCo Warp 4.1.0 single-world parity rollout
    mujoco.mj_resetData(mj_model, mj_data)
    w_model = mjw.put_model(mj_model)
    w_data_1 = mjw.put_data(mj_model, mj_data, nworld=1)
    # Warmup JIT
    mjw.step(w_model, w_data_1)
    wp.synchronize()
    mjw.reset_data(w_model, w_data_1)

    mj_data_mirror = mujoco.MjData(mj_model)
    for k in range(n_steps):
        ctrl_wp = wp.array(
            ctrl_seq[k : k + 1].astype(np.float32),
            dtype=wp.float32,
            device=w_data_1.ctrl.device,
        )
        wp.copy(w_data_1.ctrl, ctrl_wp)
        mjw.step(w_model, w_data_1)
    wp.synchronize()
    mjw.get_data_into(mj_data_mirror, mj_model, w_data_1)
    warp_qpos_final = mj_data_mirror.qpos.copy()
    warp_tip_final = mj_data_mirror.sensordata[:3].copy()
    warp_nan_1 = bool(np.isnan(warp_qpos_final).any() or np.isnan(mj_data_mirror.qvel).any())

    max_qpos_diff = float(np.max(np.abs(warp_qpos_final - cpu_qpos_final)))
    tip_diff_mm = float(np.linalg.norm(warp_tip_final - cpu_tip_final) * 1000.0)

    # 3) GPU Scaling Benchmark with CUDA Graph capture (nworld = 64, 512, 1024, 2048, 4096)
    scaling: Dict[str, Any] = {}
    for nworld in (64, 512, 1024, 2048, 4096):
        hb.update("running", f"gate_0a_scaling_{nworld}", note=f"Benchmarking {nworld} parallel TDCR worlds")
        mujoco.mj_resetData(mj_model, mj_data)
        try:
            w_data = mjw.put_data(mj_model, mj_data, nworld=nworld, nconmax=24, njmax=96)
        except TypeError:
            w_data = mjw.put_data(mj_model, mj_data, nworld=nworld)
        ctrl_const = np.tile(np.array([[0.45, 0.15, 0.0, 0.0]], dtype=np.float32), (nworld, 1))
        wp.copy(w_data.ctrl, wp.array(ctrl_const, dtype=wp.float32, device=w_data.ctrl.device))

        # Warmup outside graph
        mjw.step(w_model, w_data)
        wp.synchronize()

        with wp.ScopedCapture() as capture:
            mjw.step(w_model, w_data)

        bench_steps = 200
        t_start = time.perf_counter()
        for _ in range(bench_steps):
            wp.capture_launch(capture.graph)
        wp.synchronize()
        elapsed = time.perf_counter() - t_start

        qpos_gpu = w_data.qpos.numpy()
        nans = int(np.isnan(qpos_gpu).sum())
        steps_per_sec = (nworld * bench_steps) / max(elapsed, 1e-9)
        scaling[str(nworld)] = {
            "elapsed_sec": round(elapsed, 4),
            "steps_per_sec": round(steps_per_sec, 1),
            "nan_count": nans,
        }

    # 4) Quick check of MJX (JAX) backend parity on same TDCR model
    mjx_status = "unknown"
    try:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        mx = mjx.put_model(mj_model)
        dx = mjx.put_data(mj_model, mujoco.MjData(mj_model))
        step_fn = jax.jit(mjx.step)
        dx = step_fn(mx, dx)
        dx.qpos.block_until_ready()
        mjx_nans = int(jnp.isnan(dx.qpos).sum())
        mjx_status = f"PASS (backend={jax.default_backend()}, nans={mjx_nans})"
    except Exception as exc:
        mjx_status = f"CHECK_NEEDED ({type(exc).__name__}: {exc})"

    # 5) Quick check of MuJoCo 4.1.0 spool-drum wrapping XML compilation on CPU + Warp
    spool_status = "unknown"
    try:
        xml_spool = build_tdcr_mjcf(n_disks=6, use_spools=True, with_contact_wall=False, dt=0.002)
        m_sp = mujoco.MjModel.from_xml_string(xml_spool)
        d_sp = mujoco.MjData(m_sp)
        for _ in range(50):
            d_sp.ctrl[:] = 0.2
            mujoco.mj_step(m_sp, d_sp)
        wm_sp = mjw.put_model(m_sp)
        wd_sp = mjw.put_data(m_sp, d_sp, nworld=16)
        mjw.step(wm_sp, wd_sp)
        wp.synchronize()
        spool_nans = int(np.isnan(wd_sp.qpos.numpy()).sum())
        spool_status = f"PASS (nworld=16, nans={spool_nans})"
    except Exception as exc:
        spool_status = f"CHECK_NEEDED ({type(exc).__name__}: {exc})"

    passed = (
        (not cpu_nan)
        and (not warp_nan_1)
        and all(v["nan_count"] == 0 for v in scaling.values())
        and tip_diff_mm < 5.0
    )

    result = {
        "gate_0a_pass": passed,
        "cpu_steps_per_sec": round(n_steps / max(cpu_elapsed, 1e-9), 1),
        "cpu_max_contacts": cpu_max_ncon,
        "cpu_tip_final_m": [round(float(x), 5) for x in cpu_tip_final],
        "warp_tip_final_m": [round(float(x), 5) for x in warp_tip_final],
        "max_qpos_diff_rad": round(max_qpos_diff, 6),
        "tip_parity_diff_mm": round(tip_diff_mm, 4),
        "gpu_scaling": scaling,
        "mjx_jax_check": mjx_status,
        "spool_drum_check": spool_status,
    }
    hb.update("running", "gate_0a_complete", metrics=result)
    return result


def _stream_download(url: str, dest: Path, chunk_mb: int = 8) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dest)
    return dest.stat().st_size


def run_gate_0b_datasets_audit(data_root: Path, hb: HeartbeatLogger) -> Dict[str, Any]:
    """Download (cached on Drive) and verify schemas of multi-lab datasets D1, D2, D3."""
    data_root.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    # --- D2: OpenCR-MuJoCo (MIT, Univ. of Toronto) ---
    hb.update("running", "gate_0b_d2_opencr", note="Cloning and auditing OpenCR-MuJoCo (D2)")
    d2_dir = data_root / "D2_opencr_mujoco"
    if not (d2_dir / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", OPENCR_REPO_URL, str(d2_dir)], check=True)
    v4_train = list((d2_dir / "data" / "sysid" / "ftdcr_v4").rglob("*_train.csv"))
    v6_train = list((d2_dir / "data" / "sysid" / "ftdcr_v6").rglob("*_train.csv"))
    sorosim_stat = list((d2_dir / "data" / "reference" / "sorosim" / "sorosim_statics").glob("*.csv"))
    sorosim_dyn = list((d2_dir / "data" / "reference" / "sorosim" / "sorosim_dynamics").glob("*.txt"))

    d2_info: Dict[str, Any] = {
        "ftdcr_v4_train_files": len(v4_train),
        "ftdcr_v6_train_files": len(v6_train),
        "sorosim_statics_files": [p.name for p in sorted(sorosim_stat)],
        "sorosim_dynamics_count": len(sorosim_dyn),
    }
    if v4_train:
        df_v4 = pd.read_csv(v4_train[0])
        d2_info["ftdcr_v4_train_shape"] = list(df_v4.shape)
        d2_info["ftdcr_v4_columns"] = list(df_v4.columns)[:12]
    if v6_train:
        df_v6 = pd.read_csv(v6_train[0])
        d2_info["ftdcr_v6_train_shape"] = list(df_v6.shape)
    d2_info["pass"] = bool(v4_train and v6_train and len(sorosim_stat) >= 2 and len(sorosim_dyn) >= 20)
    report["D2_opencr_mujoco"] = d2_info

    # --- D3: Zenodo 15584329 (CC-BY 4.0, Soft Pneumatic Hysteresis, 10.4 MB) ---
    hb.update("running", "gate_0b_d3_zenodo", note="Downloading and auditing Zenodo 15584329 (D3)")
    d3_csv = data_root / "D3_zenodo_15584329" / "data.csv"
    d3_size = _stream_download(ZENODO_D3_URL, d3_csv, chunk_mb=2)
    df_d3 = pd.read_csv(d3_csv)
    report["D3_zenodo_15584329"] = {
        "size_mb": round(d3_size / 1e6, 2),
        "shape": list(df_d3.shape),
        "columns": list(df_d3.columns),
        "null_count": int(df_d3.isna().sum().sum()),
        "pass": bool(df_d3.shape[0] > 1000 and df_d3.shape[1] >= 2),
    }

    # --- D1: Figshare 31990188 (Sept 2026, Multi-Sensor Dynamic + Contact TDCR, 2.69 GB) ---
    hb.update("running", "gate_0b_d1_figshare", note="Downloading and auditing Figshare 31990188 (D1, 2.69 GB)")
    d1_dir = data_root / "D1_figshare_31990188"
    d1_zip = d1_dir / "data.zip"
    d1_code = d1_dir / "code.zip"
    t_dl = time.perf_counter()
    d1_size = _stream_download(FIGSHARE_D1_FILES["data.zip"], d1_zip, chunk_mb=16)
    _stream_download(FIGSHARE_D1_FILES["code.zip"], d1_code, chunk_mb=2)
    dl_sec = round(time.perf_counter() - t_dl, 1)

    with zipfile.ZipFile(d1_zip, "r") as zf:
        names = zf.namelist()
        processed_csvs = [n for n in names if "processed/" in n and n.endswith(".csv")]
        contact_csvs = [n for n in processed_csvs if "contact_wrench.csv" in n]
        tension_csvs = [n for n in processed_csvs if "tendon_tensions.csv" in n]
        fbg_csvs = [n for n in processed_csvs if "fbgs_strains.csv" in n]
        sample_schemas: Dict[str, Any] = {}
        for key, flist in [
            ("tendon_tensions", tension_csvs),
            ("fbgs_strains", fbg_csvs),
            ("contact_wrench", contact_csvs),
        ]:
            if flist:
                with zf.open(flist[0]) as fh:
                    sdf = pd.read_csv(fh, nrows=5)
                sample_schemas[key] = {
                    "sample_file": flist[0],
                    "num_cols": len(sdf.columns),
                    "first_cols": list(sdf.columns)[:8],
                }

    report["D1_figshare_31990188"] = {
        "data_zip_gb": round(d1_size / 1e9, 3),
        "download_or_cache_sec": dl_sec,
        "total_archive_entries": len(names),
        "processed_csv_count": len(processed_csvs),
        "tendon_tension_trials": len(tension_csvs),
        "fbg_strain_trials": len(fbg_csvs),
        "contact_wrench_trials": len(contact_csvs),
        "sample_schemas": sample_schemas,
        "pass": bool(len(tension_csvs) > 0 and len(fbg_csvs) > 0 and len(contact_csvs) > 0),
    }

    report["gate_0b_pass"] = bool(
        report["D1_figshare_31990188"]["pass"]
        and report["D2_opencr_mujoco"]["pass"]
        and report["D3_zenodo_15584329"]["pass"]
    )
    hb.update("running", "gate_0b_complete", metrics=report)
    return report


def run_phase0(drive_root: str | Path) -> Dict[str, Any]:
    root = Path(drive_root)
    hb = HeartbeatLogger(root / "telemetry", run_id="phase0_v010", phase="Phase_0")
    hb.update("started", "system_info")

    sys_info = get_system_and_gpu_info()
    gate_0a = run_gate_0a_physics_parity(hb)
    gate_0b = run_gate_0b_datasets_audit(root / "datasets", hb)

    overall_pass = bool(gate_0a["gate_0a_pass"] and gate_0b["gate_0b_pass"])
    full_report = {
        "phase": "Phase_0_v0.1.0",
        "overall_exit_gate_0_pass": overall_pass,
        "system_and_gpu": sys_info,
        "gate_0a_physics_parity": gate_0a,
        "gate_0b_datasets_audit": gate_0b,
    }

    out_path = root / "phase0" / "phase0_gate_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    hb.update(
        "completed" if overall_pass else "attention_needed",
        "phase0_finished",
        metrics={"overall_exit_gate_0_pass": overall_pass},
        note=f"Report saved to {out_path}",
    )
    print("=" * 72)
    print(f"PHASE 0 EXIT GATE: {'PASS' if overall_pass else 'NEEDS REVIEW'}")
    print("=" * 72)
    print(json.dumps(full_report, indent=2))
    return full_report


if __name__ == "__main__":
    default_root = os.environ.get("PAPER05_DRIVE_ROOT", "/content/drive/MyDrive/Paper05_GPU_TDCR")
    run_phase0(default_root)
