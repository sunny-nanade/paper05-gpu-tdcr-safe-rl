"""Reviewer #3 Forensic Verification & Bulletproofing Suite (v4.0.0).

Resolves EVERY compute-level finding from Claude Opus 5.5 Rounds 2 & 3 in one
self-contained, resumable, incrementally checkpointed GPU/CPU audit script:

  - R3-1 (N3, N18, N19): Study 1A exact ref_arc unit/base-node verification on
      500 TPU cases (N in {10, 20, 35, 50}) + primary-source D1 metadata check
      for tendon-tension sign convention and FBG column units.
  - R3-2 (N4): Study 1D 4,096-world GPU scaling re-run with ASYMMETRIC bending
      commands actively driving wall/tunnel contacts, logging verified CPU & GPU
      active contact counts (mean_ncon, max_ncon) alongside 1-thread CPU speedup.
  - R3-3 (N11, N13, N15, N20): Phase 2 multi-lab re-audit adding:
      (a) Exact closed-form Ridge/OLS M0_OLS_Exact (zero SGD underfitting),
      (b) Capacity- and loss-matched M2_MatchedGRU (hidden=128, lambda_deriv=0.025,
          params >= M3),
      (c) Mathematically consistent overall raw-RMSE reductions + weighted block-MSE
          bootstrap 95% CIs (exact match to Table 2 RMSE columns, zero Fig 3a/3b conflict),
      (d) True multi-cycle loading-unloading D3 hysteresis loop (post burn-in) +
          seed-consistent (seed=2027) D1 FBG waveform for Fig. 4.
  - R3-4 (N23): 10-seed Action-Box + Slew-Clip baseline (B6_BoxClip_ResDR_PPO)
      across T1-T4 (40 isolated runs) using the EXACT same [u_min, u_max] & slew
      limits as P0 with NO curvature/contact KKT-CBF or SSM, isolating box-clipping
      from true KKT-CBF + SSM safety gains.
  - R3-5 (N32 + R2 Held-Out Shock): Radius-aware GPU contact proxy (using exact
      per-disk capsule x-extent disk_r + 0.001) 10-seed re-audit (reporting BOTH
      strictly held-out Seeds 43-51 [n=9] AND Seeds 42-51 [n=10]) across 6
      morphologies (Uniform_Medium, Phase3_Default, Trial_34, Trial_01, Trial_12,
      AdvNSGA2_Trial_01) on T1, T3, T4, PLUS two strictly held-out OOD shocks
      (OOD_5p2N [5.2, -1.98] N at rho<=1.40; OOD_CrossAxis [+3.5, +3.2] N along
      the thin capsule y-axis), PLUS 240-ep/morphology TRUE native mj_contactForce
      CPU verification (with post-step curvature check, fixing N31!).
  - R3-6 (R2-1A 10-Seed + N31 Fix): Expand P0 vs. B4_Matched OOD stress suite
      (rho in {1.00, 1.24, 1.30, 1.40}) from 5 -> 10 seeds (42..902) for full
      statistical power, plus verify Phase 3 default T1-T4 native mj_contactForce
      with post-step curvature and unified 0.30 N threshold.
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import mujoco_warp as mjw
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
from scipy import stats

from src.hardening_h2_cbf_and_contact_audit import _sum_native_mujoco_contact_force
from src.hysteresis_models import (
    M1MemorylessMLP,
    M2VanillaGRU,
    M3PIResTDCR,
    compute_physics_regularized_loss,
)
from src.phase2_multilab_twin import _slice_windows
from src.phase3_tcc_cbf_rl import (
    AsymmetricActorCritic,
    GPUWarpTDCREnv,
    _iqm_ci,
    evaluate_policy_rollout,
    train_ppo_gpu,
)
from src.rebuttal_r2_part1_safety_and_dt import (
    OODGPUWarpTDCREnv,
    _eval_ood_regime,
    clopper_pearson_ci,
    two_sided_wilcoxon,
)
from src.tcc_cbf_filter import TCCCBFConfig, VectorizedTCCCBFFilter
from src.tdcr_multibot_models import TDCRSpec, build_parametric_tdcr_mjcf

wp.config.log_level = wp.LOG_WARNING


def _save_partial(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# =============================================================================
# R3-1: Study 1A Exact ref_arc & Base-Node Audit + D1 Primary Metadata Check
# =============================================================================
def run_r3_1_arc_and_d1_metadata(root: Path) -> Dict[str, Any]:
    opencr_dir = root / "datasets" / "D2_opencr_mujoco"
    if str(opencr_dir) not in sys.path:
        sys.path.insert(0, str(opencr_dir))

    from opencr_mujoco.evaluation.reference_data_loader import ReferenceDataLoader
    from opencr_mujoco.generators.unified_tdcr_generator import create_tdcr_from_config

    cfg = json.loads((opencr_dir / "configs" / "evaluation" / "tpu_statics.json").read_text(encoding="utf-8"))
    R = np.asarray(cfg["frame_conversion"]["file_to_mujoco"], dtype=float)
    ref_dir = opencr_dir / cfg["reference_dir"]
    try:
        loader = ReferenceDataLoader(ref_dir, frame_conversion=R)
        data_dict, n_stations, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])
    except FileNotFoundError:
        loader = ReferenceDataLoader(ref_dir / "sorosim_statics", frame_conversion=R)
        data_dict, n_stations, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])

    ref_arc = np.asarray(ref_arc, dtype=np.float64)
    ref_items = list(data_dict.items())
    n_cases = len(ref_items)
    total_len = float(cfg["generator_config"]["total_length"])
    ref_arc_max = float(np.max(ref_arc))
    ref_arc_norm = ref_arc / ref_arc_max if ref_arc_max > 0 else ref_arc.copy()

    rows = []
    for n_links in (10, 20, 35, 50):
        gen_cfg = dict(cfg["generator_config"])
        gen_cfg["total_links"] = n_links
        gen_cfg["gravity"] = "0 0 0"
        gen_cfg["timestep"] = 0.005
        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
            xml_path = tf.name
        create_tdcr_from_config(gen_cfg, xml_path)
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        os.unlink(xml_path)

        mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mj_model.opt.timestep = 0.005
        mj_model.opt.gravity[:] = 0.0

        d0 = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, d0)

        link_ids = [b for b in range(1, mj_model.nbody) if mj_model.body_mass[b] > 0]
        ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_pos")
        mid_b = link_ids[len(link_ids) // 2 - 1]
        tip_b = link_ids[-1]
        masses = mj_model.body_mass.copy()

        chain_ids = link_ids + ([ee_id] if ee_id > 0 and ee_id not in link_ids else [])
        # Exact rest-pose arc lengths from base (0,0,0) along the undeformed rod
        base_pos = np.zeros(3, dtype=np.float64)
        rest_pts = np.vstack([base_pos, d0.xpos[chain_ids]])
        seg_ds = np.linalg.norm(np.diff(rest_pts, axis=0), axis=1)
        sim_arc_m = np.concatenate([[0.0], np.cumsum(seg_ds)])
        sim_arc_norm = sim_arc_m / max(float(sim_arc_m[-1]), 1e-9)

        xfrc_t = np.zeros((n_cases, mj_model.nbody, 6), dtype=np.float32)
        ref_pts_all = np.zeros((n_cases, len(ref_arc), 3), dtype=np.float64)
        for i, ((mw, tw, gv), lpos) in enumerate(ref_items):
            g_arr = np.asarray(gv, dtype=np.float64)
            for b in link_ids:
                xfrc_t[i, b, :3] += (masses[b] * g_arr).astype(np.float32)
            xfrc_t[i, mid_b, :6] += np.asarray(mw, dtype=np.float32)
            xfrc_t[i, tip_b, :6] += np.asarray(tw, dtype=np.float32)
            ref_pts_all[i] = np.asarray(lpos, dtype=np.float64)

        w_model = mjw.put_model(mj_model)
        w_data = mjw.put_data(mj_model, mujoco.MjData(mj_model), nworld=n_cases)
        mjw.step(w_model, w_data)
        wp.synchronize()
        mjw.reset_data(w_model, w_data)

        is_sv = hasattr(wp, "spatial_vector") and w_data.xfrc_applied.dtype == wp.spatial_vector
        dt_wp = wp.spatial_vector if is_sv else wp.float32

        ramp_steps, hold_steps = 400, 800
        for k in range(1, ramp_steps + 1):
            alpha = np.float32(k / ramp_steps)
            wp.copy(
                w_data.xfrc_applied,
                wp.array(np.ascontiguousarray(xfrc_t * alpha, dtype=np.float32), dtype=dt_wp, device=w_data.xfrc_applied.device),
            )
            mjw.step(w_model, w_data)
        with wp.ScopedCapture() as cap:
            mjw.step(w_model, w_data)
        for _ in range(hold_steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()

        xpos = w_data.xpos.numpy()
        sim_chain = xpos[:, chain_ids, :]
        sim_tip = sim_chain[:, -1, :]
        ref_tip = ref_pts_all[:, -1, :]
        tip_err_mm = float(np.mean(np.linalg.norm(sim_tip - ref_tip, axis=1) * 1000.0))

        # Old (no base node, raw ref_arc) vs Exact (with base node + exact rest-pose arc length!)
        sim_arc_old = np.linspace(1.0 / len(chain_ids), 1.0, len(chain_ids))
        old_rmses, exact_rmses = [], []
        for i in range(n_cases):
            # Old buggy interpolation
            p_old = np.column_stack([np.interp(ref_arc, sim_arc_old, sim_chain[i, :, d]) for d in range(3)])
            old_rmses.append(float(np.sqrt(np.mean(np.sum((p_old - ref_pts_all[i]) ** 2, axis=1))) * 1000.0))
            # Exact arc-registered interpolation with base node (0,0,0) at s=0
            pts_full = np.vstack([base_pos, sim_chain[i]])
            p_ex = np.column_stack([np.interp(ref_arc_norm, sim_arc_norm, pts_full[:, d]) for d in range(3)])
            exact_rmses.append(float(np.sqrt(np.mean(np.sum((p_ex - ref_pts_all[i]) ** 2, axis=1))) * 1000.0))

        rows.append({
            "n_links": n_links,
            "n_chain_bodies": len(chain_ids),
            "ee_id": int(ee_id),
            "rest_first_link_s_mm": round(float(sim_arc_m[1] * 1000.0), 3),
            "rest_tip_s_mm": round(float(sim_arc_m[-1] * 1000.0), 3),
            "tip_err_mean_mm": round(tip_err_mm, 3),
            "tip_err_pct_L": round(100.0 * tip_err_mm / (total_len * 1000.0), 3),
            "shape_rmse_old_mm": round(float(np.mean(old_rmses)), 3),
            "shape_rmse_exact_mm": round(float(np.mean(exact_rmses)), 3),
            "shape_rmse_exact_pct_L": round(100.0 * float(np.mean(exact_rmses)) / (total_len * 1000.0), 3),
        })
        print(f"[R3-1 N={n_links}] tip={tip_err_mm:.3f}mm | shape_old={np.mean(old_rmses):.3f}mm -> shape_exact={np.mean(exact_rmses):.3f}mm")

    # Inspect D1 primary-source code.zip + raw CSV stats to verify N18 (tension sign) & N19 (FBG units)
    d1_meta: Dict[str, Any] = {}
    d1_code_zip = root / "datasets" / "D1_figshare_31990188" / "code.zip"
    if d1_code_zip.exists():
        with zipfile.ZipFile(d1_code_zip, "r") as zf:
            d1_meta["code_zip_files"] = zf.namelist()[:40]
            snippets = {}
            for name in zf.namelist():
                if name.endswith((".py", ".m", ".md", ".txt")) and not name.startswith("__MACOSX"):
                    try:
                        txt = zf.read(name).decode("utf-8", errors="ignore")
                        hit_lines = [
                            f"L{ln+1}: {line.strip()}"
                            for ln, line in enumerate(txt.splitlines())
                            if any(k in line.lower() for k in ("tension", "fbg", "curv", "strain", "mark", "kappa", "unit", "tare", "offset", "sign"))
                        ]
                        if hit_lines:
                            snippets[name] = hit_lines[:20]
                    except Exception:
                        pass
            d1_meta["code_zip_keyword_snippets"] = snippets

    d1_data_zip = root / "datasets" / "D1_figshare_31990188" / "data.zip"
    if d1_data_zip.exists():
        with zipfile.ZipFile(d1_data_zip, "r") as zf:
            t_files = sorted([n for n in zf.namelist() if n.endswith("processed/tendon_tensions.csv")])
            f_files = sorted([n for n in zf.namelist() if n.endswith("processed/fbgs_strains.csv")])
            if t_files:
                t_vals = []
                for tf in t_files[:10]:
                    with zf.open(tf) as fh:
                        arr = pd.read_csv(fh, header=None).to_numpy(dtype=np.float64)[:, 1:5]
                        t_vals.append(arr)
                tv = np.vstack(t_vals)
                d1_meta["tension_sample_stats"] = {
                    "min": round(float(np.nanmin(tv)), 4),
                    "p05": round(float(np.nanpercentile(tv, 5)), 4),
                    "median": round(float(np.nanmedian(tv)), 4),
                    "p95": round(float(np.nanpercentile(tv, 95)), 4),
                    "max": round(float(np.nanmax(tv)), 4),
                    "frac_negative": round(float(np.mean(tv < 0)), 4),
                }
            if f_files:
                with zf.open(f_files[0]) as fh:
                    farr = pd.read_csv(fh, header=None).to_numpy(dtype=np.float64)
                d1_meta["fbg_sample_stats"] = {
                    "shape": list(farr.shape),
                    "col1_26_min": round(float(np.nanmin(farr[:, 1:27])), 5),
                    "col1_26_median": round(float(np.nanmedian(farr[:, 1:27])), 5),
                    "col1_26_max": round(float(np.nanmax(farr[:, 1:27])), 5),
                    "extra_cols_count": int(farr.shape[1] - 27),
                }

    return {
        "ref_arc_raw": [round(float(x), 6) for x in ref_arc.tolist()],
        "ref_arc_min": round(float(np.min(ref_arc)), 6),
        "ref_arc_max": round(ref_arc_max, 6),
        "total_len_m": total_len,
        "ref_arc_is_meters": bool(abs(ref_arc_max - total_len) < 0.05),
        "ref_case0_first_pt": [round(float(x), 6) for x in ref_items[0][1][0]],
        "ref_case0_last_pt": [round(float(x), 6) for x in ref_items[0][1][-1]],
        "tpu_arc_registration_audit": rows,
        "d1_primary_metadata": d1_meta,
    }


# =============================================================================
# R3-2: Study 1D Active-Contact 4,096-World GPU Scaling (Asymmetric Bending + ncon)
# =============================================================================
def run_r3_2_study1d_active_contact() -> Dict[str, Any]:
    configs = [
        (
            "1seg_10disk_wall",
            TDCRSpec(
                n_segments=1, disks_per_segment=10, segment_lengths=[0.20],
                tendons_per_segment=4, tendon_radii=[0.012], segment_stiffness=[0.45],
                segment_damping=[0.015], contact_geom="capsule", env_mode="wall",
            ),
            np.array([0.85, 0.20, 0.05, 0.05], dtype=np.float32),
        ),
        (
            "3seg_18disk_9tendon_free",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                tendon_gear=-16.0, contact_geom="capsule", env_mode="free", iterations=40,
            ),
            np.array([0.24, 0.16, 0.16, 0.16, 0.24, 0.16, 0.22, 0.16, 0.16], dtype=np.float32),
        ),
        (
            "3seg_18disk_9tendon_tunnel",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                tendon_gear=-16.0, contact_geom="capsule", env_mode="tunnel",
            ),
            np.array([0.55, 0.08, 0.08, 0.55, 0.08, 0.08, 0.55, 0.08, 0.08], dtype=np.float32),
        ),
        (
            "3seg_18disk_9spool_v41",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                contact_geom="capsule", use_spools=True, env_mode="free",
            ),
            np.array([0.65, -0.10, -0.10, -0.10, 0.55, -0.10, 0.65, -0.10, -0.10], dtype=np.float32),
        ),
    ]

    settle_steps = 120
    bench_steps = 200
    rows = []

    for label, spec, ctrl_vec in configs:
        xml = build_parametric_tdcr_mjcf(spec)
        mj_model = mujoco.MjModel.from_xml_string(xml)
        mj_data = mujoco.MjData(mj_model)

        # Settle CPU into active contact first so benchmark measures active-contact stepping!
        for _ in range(settle_steps):
            mj_data.ctrl[:] = ctrl_vec
            mujoco.mj_step(mj_model, mj_data)

        cpu_ncons = []
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            mj_data.ctrl[:] = ctrl_vec
            mujoco.mj_step(mj_model, mj_data)
            cpu_ncons.append(int(mj_data.ncon))
        cpu_sps = bench_steps / max(time.perf_counter() - t0, 1e-9)
        cpu_mean_ncon = float(np.mean(cpu_ncons))
        cpu_max_ncon = int(np.max(cpu_ncons))

        w_model = mjw.put_model(mj_model)
        for nworld in (1, 64, 256, 512, 1024, 2048, 4096):
            mujoco.mj_resetData(mj_model, mj_data)
            try:
                w_data = mjw.put_data(mj_model, mj_data, nworld=nworld, nconmax=32, njmax=128)
            except TypeError:
                w_data = mjw.put_data(mj_model, mj_data, nworld=nworld)
            ctrl_arr = np.tile(ctrl_vec[None, :], (nworld, 1))
            wp.copy(w_data.ctrl, wp.array(ctrl_arr, dtype=wp.float32, device=w_data.ctrl.device))

            # Warmup + settle into active contact BEFORE CUDA-Graph capture
            mjw.step(w_model, w_data)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mjw.step(w_model, w_data)
            for _ in range(settle_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()

            t_s = time.perf_counter()
            for _ in range(bench_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            el = time.perf_counter() - t_s

            nans = int(np.isnan(w_data.qpos.numpy()).sum())
            gpu_sps = (nworld * bench_steps) / max(el, 1e-9)
            # Check active GPU contact count on world 0 via get_data_into
            gpu_ncon_w0 = -1
            try:
                d_chk = mujoco.MjData(mj_model)
                mjw.get_data_into(d_chk, mj_model, w_data)
                gpu_ncon_w0 = int(d_chk.ncon)
            except Exception:
                pass
            rows.append({
                "model": label,
                "nv": int(mj_model.nv),
                "nu": int(mj_model.nu),
                "nworld": nworld,
                "cpu_1thread_sps": round(cpu_sps, 1),
                "gpu_sps": round(gpu_sps, 1),
                "speedup_vs_1thread_cpu": round(gpu_sps / max(cpu_sps, 1e-9), 2),
                "cpu_mean_ncon": round(cpu_mean_ncon, 2),
                "cpu_max_ncon": cpu_max_ncon,
                "gpu_w0_end_ncon": gpu_ncon_w0,
                "nan_count": nans,
            })
            if nworld == 4096:
                print(
                    f"[R3-2 4096W {label}] gpu_sps={gpu_sps/1e6:.3f}M ({gpu_sps/cpu_sps:.1f}x vs 1-thread CPU) "
                    f"| cpu_ncon mean={cpu_mean_ncon:.1f} max={cpu_max_ncon} | gpu_w0_ncon={gpu_ncon_w0} | nans={nans}"
                )

    return {"active_contact_scaling": rows}


# =============================================================================
# R3-3: Phase 2 Exact Closed-Form OLS M0 + Capacity/Loss-Matched M2 + Consistent Stats + True D3 Loop
# =============================================================================
class M2MatchedCapacityGRU(nn.Module):
    """Capacity- and loss-matched 2-layer GRU + linear skip (params >= M3_PI_ResTDCR, NO Bouc-Wen)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.05)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + in_dim),
            nn.Linear(hidden + in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(u)
        return self.lin(u) + self.head(torch.cat([h, u], dim=-1))


def _fit_eval_ols_exact(
    X_tr: List[np.ndarray], Y_tr: List[np.ndarray], X_te: List[np.ndarray], Y_te: List[np.ndarray], ridge: float = 1e-6
) -> Dict[str, Any]:
    X_all = np.vstack(X_tr).astype(np.float64)
    Y_all = np.vstack(Y_tr).astype(np.float64)
    Xb = np.hstack([X_all, np.ones((len(X_all), 1), dtype=np.float64)])
    reg = np.eye(Xb.shape[1], dtype=np.float64) * ridge
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y_all)

    preds, trues = [], []
    for Xt, Yt in zip(X_te, Y_te):
        Xtb = np.hstack([Xt.astype(np.float64), np.ones((len(Xt), 1), dtype=np.float64)])
        preds.append((Xtb @ W).astype(np.float32))
        trues.append(Yt.astype(np.float32))
    Yp = np.vstack(preds)
    Yt = np.vstack(trues)
    err = Yp - Yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-9))
    euc_mean = float(np.mean(np.linalg.norm(err, axis=1))) if Yt.shape[1] == 3 else None
    return {
        "n_params": int(W.size),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5),
        "euc_mean": round(euc_mean, 4) if euc_mean is not None else None,
        "sq_err_per_sample": np.mean(err ** 2, axis=1).astype(np.float64),
        "Y_pred_list": preds,
    }


def _train_eval_p2_model(
    model_name: str,
    X_tr: List[np.ndarray], Y_tr: List[np.ndarray],
    X_va: List[np.ndarray], Y_va: List[np.ndarray],
    X_te: List[np.ndarray], Y_te: List[np.ndarray],
    win: int, stride: int, epochs: int, batch_size: int, seed: int, device: torch.device,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_all = np.vstack(X_tr)
    Y_all = np.vstack(Y_tr)
    x_mu = X_all.mean(axis=0, keepdims=True)
    x_sd = np.maximum(X_all.std(axis=0, keepdims=True), 1e-6)
    y_mu = Y_all.mean(axis=0, keepdims=True)
    y_sd = np.maximum(Y_all.std(axis=0, keepdims=True), 1e-6)

    nx = lambda lst: [((a - x_mu) / x_sd).astype(np.float32) for a in lst]
    ny = lambda lst: [((a - y_mu) / y_sd).astype(np.float32) for a in lst]

    Xtr_w, Ytr_w = _slice_windows(nx(X_tr), ny(Y_tr), win=win, stride=stride)
    Xva_w, Yva_w = _slice_windows(nx(X_va), ny(Y_va), win=win, stride=max(win // 2, 1))
    in_d, out_d = X_all.shape[1], Y_all.shape[1]

    if model_name == "M1_MemorylessMLP":
        model = M1MemorylessMLP(in_d, out_d, hidden=128).to(device)
        lam_d, lam_r = 0.0, 0.0
    elif model_name == "M2_VanillaGRU":
        model = M2VanillaGRU(in_d, out_d, hidden=96).to(device)
        lam_d, lam_r = 0.0, 0.0
    elif model_name == "M2_MatchedGRU":
        model = M2MatchedCapacityGRU(in_d, out_d, hidden=128).to(device)
        lam_d, lam_r = 0.025, 0.0  # EXACT same derivative loss as M3!
    elif model_name == "M3_PI_ResTDCR":
        model = M3PIResTDCR(in_d, out_d, n_bw_elements=2, hidden=112).to(device)
        lam_d, lam_r = 0.025, 2e-4
    else:
        raise ValueError(model_name)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xtr_w), torch.from_numpy(Ytr_w)),
        batch_size=batch_size, shuffle=True,
    )
    xva_t = torch.from_numpy(Xva_w).to(device)
    yva_t = torch.from_numpy(Yva_w).to(device)

    best_v, best_st = float("inf"), None
    for _ in range(epochs):
        model.train()
        for bx, by in dl:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = compute_physics_regularized_loss(model, bx, by, lambda_deriv=lam_d, lambda_res=lam_r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.mean((model(xva_t) - yva_t) ** 2).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for Xt, Yt in zip(X_te, Y_te):
            xn = torch.from_numpy(((Xt - x_mu) / x_sd).astype(np.float32)).unsqueeze(0).to(device)
            yh = model(xn).squeeze(0).cpu().numpy() * y_sd + y_mu
            preds.append(yh.astype(np.float32))
            trues.append(Yt.astype(np.float32))
    Yp = np.vstack(preds)
    Yt = np.vstack(trues)
    err = Yp - Yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-9))
    euc_mean = float(np.mean(np.linalg.norm(err, axis=1))) if out_d == 3 else None
    return {
        "n_params": n_params,
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5),
        "euc_mean": round(euc_mean, 4) if euc_mean is not None else None,
        "sq_err_per_sample": np.mean(err ** 2, axis=1).astype(np.float64),
        "Y_pred_list": preds,
    }


def _consistent_rmse_block_stats(sq_base: np.ndarray, sq_prop: np.ndarray, n_boot: int = 2000) -> Dict[str, Any]:
    """Mathematically consistent overall raw-RMSE reduction % + weighted block-MSE bootstrap CI + two-sided Wilcoxon."""
    n = min(len(sq_base), len(sq_prop))
    n_blocks = min(100, max(10, n // 20))
    idx_blocks = np.array_split(np.arange(n), n_blocks)
    weights = np.array([len(b) for b in idx_blocks], dtype=np.float64)
    wb = weights / weights.sum()

    mse_b = np.array([float(np.mean(sq_base[b])) for b in idx_blocks], dtype=np.float64)
    mse_p = np.array([float(np.mean(sq_prop[b])) for b in idx_blocks], dtype=np.float64)

    rmse_b = float(np.sqrt(np.sum(wb * mse_b)))
    rmse_p = float(np.sqrt(np.sum(wb * mse_p)))
    raw_red_pct = 100.0 * (rmse_b - rmse_p) / max(rmse_b, 1e-12)

    rng = np.random.default_rng(2026)
    boots = []
    for _ in range(n_boot):
        ii = rng.integers(0, n_blocks, size=n_blocks)
        wi = weights[ii]
        wi = wi / wi.sum()
        rb = float(np.sqrt(np.sum(wi * mse_b[ii])))
        rp = float(np.sqrt(np.sum(wi * mse_p[ii])))
        boots.append(100.0 * (rb - rp) / max(rb, 1e-12))

    # Two-sided exact/asymptotic Wilcoxon on block RMSEs
    eb_blk = np.sqrt(mse_b)
    ep_blk = np.sqrt(mse_p)
    try:
        p_two = float(stats.wilcoxon(eb_blk, ep_blk, alternative="two-sided").pvalue)
    except Exception:
        p_two = 1.0

    return {
        "raw_rmse_base": round(rmse_b, 5),
        "raw_rmse_prop": round(rmse_p, 5),
        "raw_rmse_reduction_pct": round(raw_red_pct, 2),
        "ci95_low_pct": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_high_pct": round(float(np.percentile(boots, 97.5)), 2),
        "wilcoxon_p_two_sided": float(f"{p_two:.3e}"),
        "n_blocks": int(n_blocks),
    }


def run_r3_3_phase2_ols_matched_and_waveforms(root: Path, device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {"benchmarks": {}, "waveforms_v4": {}}
    models_nn = ["M1_MemorylessMLP", "M2_VanillaGRU", "M2_MatchedGRU", "M3_PI_ResTDCR"]

    def _run_suite(
        label: str,
        Xtr: List[np.ndarray], Ytr: List[np.ndarray],
        Xva: List[np.ndarray], Yva: List[np.ndarray],
        Xte: List[np.ndarray], Yte: List[np.ndarray],
        win: int, stride: int, epochs: int, batch_size: int, seeds: List[int],
    ) -> Tuple[Dict[str, Any], Dict[str, List[np.ndarray]]]:
        ols = _fit_eval_ols_exact(Xtr, Ytr, Xte, Yte)
        by_model: Dict[str, Any] = {
            "M0_OLS_Exact": {
                "n_params": ols["n_params"],
                "rmse_mean": ols["rmse"],
                "rmse_std": 0.0,
                "mae_mean": ols["mae"],
                "r2_mean": ols["r2"],
                "euc_mean": ols["euc_mean"],
            }
        }
        sq_bank: Dict[str, np.ndarray] = {"M0_OLS_Exact": ols["sq_err_per_sample"]}
        seed0_preds: Dict[str, List[np.ndarray]] = {"M0_OLS_Exact": ols["Y_pred_list"]}

        for m in models_nn:
            rmses, maes, r2s, eucs, sqs = [], [], [], [], []
            n_p = 0
            for idx_s, sd in enumerate(seeds):
                res = _train_eval_p2_model(m, Xtr, Ytr, Xva, Yva, Xte, Yte, win, stride, epochs, batch_size, sd, device)
                n_p = res["n_params"]
                rmses.append(res["rmse"]); maes.append(res["mae"]); r2s.append(res["r2"])
                if res["euc_mean"] is not None:
                    eucs.append(res["euc_mean"])
                sqs.append(res["sq_err_per_sample"])
                if idx_s == 0:
                    seed0_preds[m] = res["Y_pred_list"]
            # Average squared error across seeds -> sqrt(mean(sq_avg)) matches mean-squared error across seeds cleanly!
            sq_bank[m] = np.mean(np.stack(sqs, axis=0), axis=0)
            by_model[m] = {
                "n_params": n_p,
                "rmse_mean": round(float(np.mean(rmses)), 5),
                "rmse_std": round(float(np.std(rmses)), 5),
                "mae_mean": round(float(np.mean(maes)), 5),
                "r2_mean": round(float(np.mean(r2s)), 5),
                "euc_mean": round(float(np.mean(eucs)), 4) if eucs else None,
            }

        comps = {}
        for bm in ("M0_OLS_Exact", "M1_MemorylessMLP", "M2_VanillaGRU", "M2_MatchedGRU"):
            comps[f"M3_vs_{bm}"] = _consistent_rmse_block_stats(sq_bank[bm], sq_bank["M3_PI_ResTDCR"])
            # Also exact ratio of seed-averaged RMSE columns
            rb_col = by_model[bm]["rmse_mean"]
            rp_col = by_model["M3_PI_ResTDCR"]["rmse_mean"]
            comps[f"M3_vs_{bm}"]["col_rmse_reduction_pct"] = round(100.0 * (rb_col - rp_col) / max(rb_col, 1e-12), 2)

        print(
            f"[R3-3 {label}] M0_OLS={by_model['M0_OLS_Exact']['rmse_mean']:.5f} | "
            f"M1={by_model['M1_MemorylessMLP']['rmse_mean']:.5f} | "
            f"M2={by_model['M2_VanillaGRU']['rmse_mean']:.5f} | "
            f"M2_Match({by_model['M2_MatchedGRU']['n_params']}p)={by_model['M2_MatchedGRU']['rmse_mean']:.5f} | "
            f"M3({by_model['M3_PI_ResTDCR']['n_params']}p)={by_model['M3_PI_ResTDCR']['rmse_mean']:.5f} | "
            f"vsOLS={comps['M3_vs_M0_OLS_Exact']['raw_rmse_reduction_pct']}% vsM2M={comps['M3_vs_M2_MatchedGRU']['raw_rmse_reduction_pct']}%"
        )
        return {"by_model": by_model, "paired_comparisons": comps}, seed0_preds

    # --- Load D1 ---
    d1_zip = root / "datasets" / "D1_figshare_31990188" / "data.zip"
    trials = []
    with zipfile.ZipFile(d1_zip, "r") as zf:
        for af in sorted([n for n in zf.namelist() if n.endswith("processed/angles.csv")]):
            prefix = af[: -len("angles.csv")]
            tf = prefix + "tendon_tensions.csv"
            ff = prefix + "fbgs_strains.csv"
            bf = prefix + "base_wrench.csv"
            cf = prefix + "contact_wrench.csv"
            if tf not in zf.namelist():
                continue
            read_c = lambda name: pd.read_csv(zf.open(name), header=None).to_numpy(dtype=np.float32)
            ang, ten = read_c(af), read_c(tf)
            n_min = min(len(ang), len(ten))
            sl = slice(0, n_min, 4)
            rec: Dict[str, Any] = {"trial_id": prefix.strip("/"), "angles": ang[sl, 1:5], "tensions": ten[sl, 1:5]}
            if ff in zf.namelist():
                fbg = read_c(ff)
                n_m = min(n_min, len(fbg))
                kappas = fbg[:n_m:4, 1:27]
                rec["curvatures"] = np.stack([
                    np.max(kappas, axis=1), np.mean(kappas, axis=1),
                    kappas[:, kappas.shape[1] // 2], kappas[:, -1],
                ], axis=1).astype(np.float32)
            if bf in zf.namelist():
                bw = read_c(bf)
                rec["base_wrench"] = bw[: min(n_min, len(bw)) : 4, 1:7]
            if cf in zf.namelist():
                cw = read_c(cf)
                rec["contact_wrench"] = cw[: min(n_min, len(cw)) : 4, 1:7]
            trials.append(rec)

    clean = [tr for tr in trials if not np.isnan(tr["angles"]).any() and not np.isnan(tr["tensions"]).any() and len(tr["angles"]) >= 100]
    perm_t = np.random.default_rng(2026).permutation(len(clean))
    n_tr, n_va = max(1, int(round(0.70 * len(clean)))), max(1, int(round(0.15 * len(clean))))
    tr_i, va_i, te_i = perm_t[:n_tr], perm_t[n_tr : n_tr + n_va], perm_t[n_tr + n_va :]

    res_d1t, preds_d1t = _run_suite(
        "D1_Tension",
        [clean[i]["angles"] for i in tr_i], [clean[i]["tensions"] for i in tr_i],
        [clean[i]["angles"] for i in va_i], [clean[i]["tensions"] for i in va_i],
        [clean[i]["angles"] for i in te_i], [clean[i]["tensions"] for i in te_i],
        win=128, stride=32, epochs=45, batch_size=64, seeds=[42, 102, 202],
    )
    out["benchmarks"]["D1_tension"] = res_d1t

    # Export D1 Tension waveform from seed-42 benchmark model (same test split!)
    te_trials_t = [clean[i] for i in te_i]
    best_te_idx = int(np.argmax([float(np.ptp(r["tensions"])) for r in te_trials_t]))
    te_t = te_trials_t[best_te_idx]
    ch_t = int(np.argmax(np.ptp(te_t["tensions"], axis=0)))
    n_sh = min(360, len(te_t["tensions"]))
    out["waveforms_v4"]["D1_tension"] = {
        "trial_id": te_t["trial_id"],
        "channel": ch_t + 1,
        "t_s": [round(i * 0.04, 3) for i in range(n_sh)],
        "y_real_N": [round(float(v), 4) for v in te_t["tensions"][:n_sh, ch_t]],
        "preds_N": {
            m: [round(float(v), 4) for v in preds_d1t[m][best_te_idx][:n_sh, ch_t]]
            for m in ("M0_OLS_Exact", "M2_MatchedGRU", "M3_PI_ResTDCR")
        },
    }

    # D1 FBG Curvature (EXACT seed=2027 split matching Table 2!)
    fbg_trials = [tr for tr in clean if "curvatures" in tr and not np.isnan(tr["curvatures"]).any()]
    perm_f = np.random.default_rng(2027).permutation(len(fbg_trials))
    nf_tr, nf_va = max(1, int(round(0.70 * len(fbg_trials)))), max(1, int(round(0.15 * len(fbg_trials))))
    f_tr, f_va, f_te = perm_f[:nf_tr], perm_f[nf_tr : nf_tr + nf_va], perm_f[nf_tr + nf_va :]

    res_d1k, preds_d1k = _run_suite(
        "D1_FBG_Curvature",
        [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_tr], [fbg_trials[i]["curvatures"] for i in f_tr],
        [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_va], [fbg_trials[i]["curvatures"] for i in f_va],
        [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_te], [fbg_trials[i]["curvatures"] for i in f_te],
        win=128, stride=32, epochs=45, batch_size=64, seeds=[42, 102, 202],
    )
    out["benchmarks"]["D1_curvature"] = res_d1k
    te_trials_k = [fbg_trials[i] for i in f_te]
    best_k_idx = int(np.argmax([float(np.ptp(r["curvatures"][:, 0])) for r in te_trials_k]))
    te_k = te_trials_k[best_k_idx]
    n_shk = min(360, len(te_k["curvatures"]))
    out["waveforms_v4"]["D1_curvature"] = {
        "trial_id": te_k["trial_id"],
        "t_s": [round(i * 0.04, 3) for i in range(n_shk)],
        "y_real_inv_m": [round(float(v), 4) for v in te_k["curvatures"][:n_shk, 0]],
        "preds_inv_m": {
            m: [round(float(v), 4) for v in preds_d1k[m][best_k_idx][:n_shk, 0]]
            for m in ("M0_OLS_Exact", "M2_MatchedGRU", "M3_PI_ResTDCR")
        },
    }

    # D1 Contact 5-Fold LOTO (M0_OLS_Exact + M1/M2/M2_Matched/M3)
    contact_trials = [
        tr for tr in clean
        if "contact_wrench" in tr and "base_wrench" in tr
        and not np.isnan(tr["contact_wrench"]).any() and not np.isnan(tr["base_wrench"]).any()
    ]
    loto_res = {}
    for m in ["M0_OLS_Exact"] + models_nn:
        frmses, fmaes = [], []
        for fi in range(len(contact_trials)):
            tr_c = [t for j, t in enumerate(contact_trials) if j != fi]
            te_c = [contact_trials[fi]]
            def _mk(lst):
                xs, ys = [], []
                for t in lst:
                    L = min(len(t["angles"]), len(t["tensions"]), len(t["base_wrench"]), len(t["contact_wrench"]))
                    xs.append(np.hstack([t["angles"][:L], t["tensions"][:L], t["base_wrench"][:L]]).astype(np.float32))
                    ys.append(t["contact_wrench"][:L, :3].astype(np.float32))
                return xs, ys
            Xc_tr, Yc_tr = _mk(tr_c)
            Xc_te, Yc_te = _mk(te_c)
            if m == "M0_OLS_Exact":
                rc = _fit_eval_ols_exact(Xc_tr, Yc_tr, Xc_te, Yc_te)
            else:
                rc = _train_eval_p2_model(m, Xc_tr, Yc_tr, Xc_tr[-1:], Yc_tr[-1:], Xc_te, Yc_te, 96, 24, 40, 64, 42 + fi, device)
            frmses.append(rc["rmse"]); fmaes.append(rc["mae"])
        loto_res[m] = {
            "mean_rmse_N": round(float(np.mean(frmses)), 4),
            "std_rmse_N": round(float(np.std(frmses)), 4),
            "mean_mae_N": round(float(np.mean(fmaes)), 4),
            "fold_rmses_N": [round(x, 4) for x in frmses],
        }
    out["benchmarks"]["D1_contact_loto"] = loto_res
    print(f"[R3-3 D1_Contact_LOTO] M0_OLS={loto_res['M0_OLS_Exact']['mean_rmse_N']}N | M1={loto_res['M1_MemorylessMLP']['mean_rmse_N']}N | M2M={loto_res['M2_MatchedGRU']['mean_rmse_N']}N | M3={loto_res['M3_PI_ResTDCR']['mean_rmse_N']}N")

    # --- D2 OpenCR ftdcr_v4 & ftdcr_v6 ---
    for rname in ("ftdcr_v4", "ftdcr_v6"):
        rdir = root / "datasets" / "D2_opencr_mujoco" / "data" / "sysid" / rname
        df_tr = pd.read_csv(sorted(rdir.rglob("*_train.csv"))[0])
        df_va = pd.read_csv(sorted(rdir.rglob("*_val.csv"))[0])
        scols = [c for c in df_tr.columns if c.startswith("servo_")]
        tcols = ["tip_x", "tip_y", "tip_z"]
        sc = 1000.0 if float(df_tr[tcols].abs().max().max()) < 2.0 else 1.0
        Xtr_f = df_tr[scols].to_numpy(np.float32)
        Ytr_f = df_tr[tcols].to_numpy(np.float32) * sc
        Xte_f = df_va[scols].to_numpy(np.float32)
        Yte_f = df_va[tcols].to_numpy(np.float32) * sc
        sp = int(round(0.85 * len(Xtr_f)))
        res_d2, preds_d2 = _run_suite(
            f"D2_{rname}",
            [Xtr_f[:sp]], [Ytr_f[:sp]], [Xtr_f[sp:]], [Ytr_f[sp:]], [Xte_f], [Yte_f],
            win=64, stride=8, epochs=60, batch_size=32, seeds=[42, 102, 202, 302, 402],
        )
        out["benchmarks"][f"D2_{rname}"] = res_d2
        if rname == "ftdcr_v4":
            n2 = min(220, len(Yte_f))
            out["waveforms_v4"]["D2_ftdcr_v4"] = {
                "idx": list(range(n2)),
                "preds_euc_err_mm": {
                    m: [round(float(v), 3) for v in np.linalg.norm(preds_d2[m][0] - Yte_f, axis=1)[:n2]]
                    for m in ("M0_OLS_Exact", "M2_MatchedGRU", "M3_PI_ResTDCR")
                },
            }

    # --- D3 Zenodo Pneumatic Hysteresis ---
    df3 = pd.read_csv(root / "datasets" / "D3_zenodo_15584329" / "data.csv")
    X3 = df3[["Input"]].to_numpy(np.float32)[::10]
    Y3 = df3[["Output"]].to_numpy(np.float32)[::10]
    i1, i2 = int(0.70 * len(X3)), int(0.85 * len(X3))
    res_d3, preds_d3 = _run_suite(
        "D3_Pneumatic",
        [X3[:i1]], [Y3[:i1]], [X3[i1:i2]], [Y3[i1:i2]], [X3[i2:]], [Y3[i2:]],
        win=160, stride=32, epochs=45, batch_size=64, seeds=[42, 102, 202],
    )
    out["benchmarks"]["D3_pneumatic"] = res_d3

    # Export ENTIRE post-burn-in held-out D3 test block (zero cherry-picking, stride=2 -> ~1,700 pts covering full loading+unloading cycles!)
    u_te = X3[i2:, 0]
    y_te = Y3[i2:, 0]
    burn = min(200, len(u_te) // 10)
    sl_l = slice(burn, len(u_te), 2)
    out["waveforms_v4"]["D3_pneumatic_loop"] = {
        "burnin_start_idx": int(burn),
        "stride": 2,
        "window_len": int(len(u_te[sl_l])),
        "u_min": round(float(np.min(u_te[sl_l])), 5),
        "u_max": round(float(np.max(u_te[sl_l])), 5),
        "u_in": [round(float(v), 5) for v in u_te[sl_l]],
        "y_real": [round(float(v), 6) for v in y_te[sl_l]],
        "preds": {
            m: [round(float(v), 6) for v in preds_d3[m][0][sl_l, 0]]
            for m in ("M0_OLS_Exact", "M2_MatchedGRU", "M3_PI_ResTDCR")
        },
    }
    print(f"[R3-3 D3 Full Post-BurnIn Loop] start={burn}, pts={len(u_te[sl_l])}, u in [{out['waveforms_v4']['D3_pneumatic_loop']['u_min']}, {out['waveforms_v4']['D3_pneumatic_loop']['u_max']}]")
    return out


# =============================================================================
# R3-4: 10-Seed Action-Box + Slew-Clip Baseline (B6_BoxClip_ResDR_PPO) across T1-T4
# =============================================================================
class BoxSlewOnlyFilter(VectorizedTCCCBFFilter):
    """Strict 1-line Action-Box + Slew-Clip control (exact P0 [u_min, u_max] & +/-du_max, ZERO KKT-CBF/SSM)."""

    @torch.no_grad()
    def filter_action(
        self, u_nom, u_prev, seg_deflect_xy, seg_kappa, contact_force_N, contact_push_dir_xy,
        contact_force_dot_N_s=None, sep_dist_m=None, approach_vel_m_s=None,
    ):
        u = torch.nan_to_num(u_nom, nan=self.u_min).clone()
        lo = torch.maximum(torch.full_like(u, self.u_min), u_prev - self.cfg.du_max)
        hi = torch.minimum(torch.full_like(u, self.u_max), u_prev + self.cfg.du_max)
        u = torch.clamp(u, lo, hi)
        return u, {
            "intervention_l2": torch.zeros(u.shape[0], device=u.device),
            "curv_barrier_active": torch.zeros(u.shape[0], dtype=torch.bool, device=u.device),
            "force_barrier_active": torch.zeros(u.shape[0], dtype=torch.bool, device=u.device),
        }


def run_r3_4_boxclip_baseline_10seed(cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    seeds = [42, 102, 202, 302, 402, 502, 602, 702, 802, 902]
    out: Dict[str, Any] = {"seeds": seeds, "tasks": {}}

    for task in ("T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding"):
        env = GPUWarpTDCREnv(task, n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=42)
        env.cbf_robust = BoxSlewOnlyFilter(cbf_cfg, device=device, robust_mode=True)
        env_t4 = None
        if task == "T3_FragileWallSliding":
            env_t4 = GPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999)
            env_t4.cbf_robust = BoxSlewOnlyFilter(cbf_cfg, device=device, robust_mode=True)

        rows, rows_t4 = [], []
        n_iters = 95 if task == "T2_WholeBodyObjectPush" else 80
        for sd in seeds:
            # Train WITH ResDR + Box/Slew filter ONLY (NO CBF/SSM reward penalties -> apply_cbf=True with robust_cbf=True
            #Wait: in GPUWarpTDCREnv.step, apply_cbf=True & robust_cbf=True adds force penalty -1.8*v_f - 1.5*f_margin_excess!
            # We pass robust_cbf=False to GPUWarpTDCREnv.step by binding cbf_nominal = BoxSlewOnlyFilter(robust_mode=True)
            # so B6 gets PURE box+slew clipping with NO CBF intervention or force-margin reward shaping!)
            env.cbf_nominal = BoxSlewOnlyFilter(cbf_cfg, device=device, robust_mode=True)
            env.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            pol = train_ppo_gpu(env, apply_cbf=True, robust_cbf=False, use_lagrangian=False, n_iters=n_iters, rollout_len=24, seed=sd)
            env.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            ev = evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=False)
            rows.append({"seed": sd, **ev})
            if env_t4 is not None:
                env_t4.cbf_nominal = BoxSlewOnlyFilter(cbf_cfg, device=device, robust_mode=True)
                env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
                e4 = evaluate_policy_rollout(env_t4, pol, apply_cbf=True, robust_cbf=False)
                rows_t4.append({"seed": sd, **e4})
            del pol

        def _agg(rlist):
            return {
                "safe_success_pct": _iqm_ci([r["safe_success_pct"] for r in rlist]),
                "task_success_pct": _iqm_ci([r["task_success_pct"] for r in rlist]),
                "any_violation_pct": _iqm_ci([r["any_violation_pct"] for r in rlist]),
                "tension_viol_pct_mean": round(float(np.mean([r["tension_viol_pct"] for r in rlist])), 2),
                "curvature_viol_pct_mean": round(float(np.mean([r["curvature_viol_pct"] for r in rlist])), 2),
                "iso_force_viol_pct_mean": round(float(np.mean([r["iso_force_viol_pct"] for r in rlist])), 2),
                "p95_contact_force_N": round(float(np.mean([r["p95_contact_force_N"] for r in rlist])), 3),
                "p95_curvature_inv_m": round(float(np.mean([r["p95_curvature_inv_m"] for r in rlist])), 3),
                "per_seed_safe_pct": [r["safe_success_pct"] for r in rlist],
            }

        out["tasks"][task] = _agg(rows)
        print(
            f"[R3-4 B6_BoxClip {task}] safe_iqm={out['tasks'][task]['safe_success_pct']['iqm']}% "
            f"(T={out['tasks'][task]['tension_viol_pct_mean']}%, K={out['tasks'][task]['curvature_viol_pct_mean']}%, "
            f"F={out['tasks'][task]['iso_force_viol_pct_mean']}%, p95F={out['tasks'][task]['p95_contact_force_N']}N)"
        )
        if rows_t4:
            out["tasks"]["T4_AdversarialRealTwin"] = _agg(rows_t4)
            t4s = out["tasks"]["T4_AdversarialRealTwin"]
            print(
                f"[R3-4 B6_BoxClip T4_AdversarialRealTwin] safe_iqm={t4s['safe_success_pct']['iqm']}% "
                f"(T={t4s['tension_viol_pct_mean']}%, K={t4s['curvature_viol_pct_mean']}%, "
                f"F={t4s['iso_force_viol_pct_mean']}%, p95F={t4s['p95_contact_force_N']}N)"
            )
        del env
        if env_t4 is not None:
            del env_t4
        gc.collect()
        torch.cuda.empty_cache()

    return out


# =============================================================================
# R3-5: Radius-Aware Proxy Phase 4 10-Seed Re-Audit + 2 Held-Out OOD Shocks + 240-Ep Native Force
# =============================================================================
class RadiusAwareOODEnv(OODGPUWarpTDCREnv):
    """Fixes N32: computes contact onset from EXACT per-disk capsule x-extent (disk_r + 0.001)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        d_per_seg = self.spec.disks_per_segment
        seg_r = (self.spec.tendon_radii + [self.spec.tendon_radii[-1]] * self.spec.n_segments)[: self.spec.n_segments]
        # Capsule horizontal half-extent = (disk_r - disk_h) + 1.4*disk_h = disk_r + 0.001, disk_r = r_t + 0.004
        disk_x_ext = [seg_r[i // d_per_seg] + 0.004 + 0.001 for i in range(self.spec.n_segments * d_per_seg)]
        self.disk_x_ext = torch.tensor(disk_x_ext, dtype=torch.float32, device=self.device).view(1, -1)
        self.custom_shock_xy: Optional[Tuple[float, float]] = None

    def _read_state(self) -> Dict[str, torch.Tensor]:
        st = super()._read_state()
        all_xpos = torch.nan_to_num(wp.to_torch(self.w_data.xpos), nan=0.0, posinf=1.0, neginf=-1.0)
        disk_xpos = all_xpos[:, self.disk_body_ids, :]
        if self.spec.env_mode in ("fragile_slide", "wall"):
            x_face = 0.064 if self.spec.env_mode == "fragile_slide" else 0.047
            x_onset = x_face - self.disk_x_ext  # (1, 18) EXACT per-disk contact onset!
            pen = torch.clamp(disk_xpos[:, :, 0] - x_onset, min=0.0)
            st["contact_f"] = torch.sum(pen * 440.0, dim=-1).clamp(0.0, 30.0)
            st["sep_dist"] = torch.clamp((x_onset - disk_xpos[:, :, 0]).min(dim=-1).values, min=0.0).clamp(0.0, 0.10)
        elif self.spec.env_mode == "tunnel":
            x_w_onset = 0.087 - self.disk_x_ext
            p_r = 0.018 + self.disk_x_ext
            pen_w = torch.clamp(torch.abs(disk_xpos[:, :, 0]) - x_w_onset, min=0.0)
            d_p1 = torch.sqrt((disk_xpos[:, :, 0] - 0.042) ** 2 + (disk_xpos[:, :, 2] - 0.114) ** 2)
            d_p2 = torch.sqrt((disk_xpos[:, :, 0] + 0.038) ** 2 + (disk_xpos[:, :, 2] - 0.204) ** 2)
            pen_p = torch.clamp(p_r - d_p1, min=0.0) + torch.clamp(p_r - d_p2, min=0.0)
            st["contact_f"] = torch.sum((pen_w + pen_p) * 380.0, dim=-1).clamp(0.0, 30.0)
            sep_w = (x_w_onset - torch.abs(disk_xpos[:, :, 0])).min(dim=-1).values
            sep_p = torch.minimum((d_p1 - p_r).min(dim=-1).values, (d_p2 - p_r).min(dim=-1).values)
            st["sep_dist"] = torch.clamp(torch.minimum(sep_w, sep_p), min=0.0).clamp(0.0, 0.10)
        return st


def _eval_custom_shock_gpu(
    env: RadiusAwareOODEnv, pol: AsymmetricActorCritic,
    shock_x: float, shock_y: float, rho_lo: float, rho_hi: float, hyst_hi: float, backlash_hi: float, eval_seed: int,
) -> Dict[str, float]:
    env.configure_regime(use_resdr=True, adversarial=True, seed=eval_seed)
    env.set_custom_ood(rho_lo, rho_hi, hyst_hi, backlash_hi, shock_x)
    obs, priv = env.reset()
    for _ in range(env.max_steps):
        with torch.no_grad():
            act, _, _, _ = pol.get_action_and_value(obs, priv, deterministic=True)
        orig_adv = env.adversarial_real_twin
        env.adversarial_real_twin = False
        if hasattr(env.w_data, "xfrc_applied"):
            xf = wp.to_torch(env.w_data.xfrc_applied)
            xf.zero_()
            in_shock = (env.step_count >= 50) & (env.step_count <= 68)
            if in_shock.any():
                xf[in_shock, env.tip_body_id, 0] = shock_x
                xf[in_shock, env.tip_body_id, 1] = shock_y
        obs, priv, _, _, _ = env.step(act, apply_cbf=True, robust_cbf=True)
        env.adversarial_real_twin = orig_adv

    task_succ = (env.ep_min_dist < 0.030) & (env.ep_max_force >= 0.30)
    any_viol = (env.ep_viol_tension > 0) | (env.ep_viol_curv > 0) | (env.ep_viol_force > 0)
    safe_succ = task_succ & (~any_viol)
    return {
        "safe_success_pct": round(float(safe_succ.float().mean().item() * 100.0), 2),
        "task_success_pct": round(float(task_succ.float().mean().item() * 100.0), 2),
        "any_viol_pct": round(float(any_viol.float().mean().item() * 100.0), 2),
        "tension_viol_pct": round(float((env.ep_viol_tension > 0).float().mean().item() * 100.0), 2),
        "curv_viol_pct": round(float((env.ep_viol_curv > 0).float().mean().item() * 100.0), 2),
        "force_viol_pct": round(float((env.ep_viol_force > 0).float().mean().item() * 100.0), 2),
        "p95_force_N": round(float(torch.quantile(env.ep_max_force, 0.95).item()), 3),
        "p95_kappa": round(float(torch.quantile(env.ep_max_kappa, 0.95).item()), 3),
    }


def _native_cpu_chunk_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Pure-CPU spawn worker running a deterministic slice of MuJoCo 4.1.0 native mj_contactForce episodes."""
    xml, spec_env_mode, seg_lengths, disk_x_ext, state_dict_np, cbf_dict, adv, use_native_fb, use_radius_aware_proxy, ep_indices = args
    torch.set_num_threads(1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    pol = AsymmetricActorCritic(29, 14, 9, hidden=128)
    pol.load_state_dict({k: torch.from_numpy(v) for k, v in state_dict_np.items()})
    pol.eval()
    cbf_cfg = TCCCBFConfig(**cbf_dict)
    cbf_cpu = VectorizedTCCCBFFilter(cbf_cfg, device=torch.device("cpu"), robust_mode=True)

    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
    pay_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload_obj")
    tip_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "disk_18")
    disk_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"disk_{i}") for i in range(1, 19)]
    disk_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"disk_geom_{i}") for i in range(1, 19)}
    j_start = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bx_1")])
    seg_lens = torch.tensor(seg_lengths, dtype=torch.float32).view(1, -1)

    ep_max_p, ep_max_n, ep_max_k = [], [], []
    n_fviol, n_kviol, n_tviol, n_safe = 0, 0, 0, 0
    for ep_idx in ep_indices:
        rng = np.random.default_rng(2026 + int(ep_idx))
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        if spec_env_mode == "tunnel":
            tgt = np.array([rng.uniform(-0.072, 0.072), rng.uniform(-0.068, 0.068), rng.uniform(0.255, 0.295)], np.float32)
        elif spec_env_mode == "coiling":
            tgt = np.array([rng.uniform(0.106, 0.138), rng.uniform(-0.035, 0.035), 0.233], np.float32)
        else:
            tgt = np.array([0.064, rng.uniform(-0.050, 0.050), rng.uniform(0.250, 0.285)], np.float32)

        if adv:
            act_scale = rng.uniform(0.78, 1.24, size=9).astype(np.float32)
            hyst_g = float(rng.uniform(0.16, 0.28))
            blash = rng.uniform(0.016, 0.032, size=9).astype(np.float32)
        else:
            act_scale = np.ones(9, dtype=np.float32)
            hyst_g = 0.0
            blash = np.zeros(9, dtype=np.float32)

        u_prev = torch.full((1, 9), 0.12, dtype=torch.float32)
        u_hz = np.zeros(9, dtype=np.float32)
        prev_f, prev_sep = 0.0, 0.05
        m_p, m_n, m_k, min_d, min_obj = 0.0, 0.0, 0.0, 9.9, 9.9
        vt_ep, vk_ep, vf_ep = False, False, False

        for st_i in range(120):
            q = np.clip(d.qpos[j_start : j_start + 36], -0.55, 0.55).astype(np.float32)
            qs = torch.from_numpy(q).view(1, 3, 6, 2)
            sdxy = torch.stack([qs[:, :, :, 1].sum(dim=2), -qs[:, :, :, 0].sum(dim=2)], dim=-1)
            sk = torch.linalg.norm(sdxy, dim=-1) / seg_lens
            tip = d.site_xpos[tip_sid].astype(np.float32)
            dx = d.xpos[disk_ids].astype(np.float32)

            if spec_env_mode in ("fragile_slide", "wall"):
                x_on = (0.064 - disk_x_ext) if use_radius_aware_proxy else 0.048
                cf_p = float(np.sum(np.maximum(dx[:, 0] - x_on, 0.0) * 440.0))
                sep = float(max(0.0, np.min(x_on - dx[:, 0])))
                pdir = torch.tensor([[1.0, 0.0]])
            elif spec_env_mode == "tunnel":
                x_on = (0.087 - disk_x_ext) if use_radius_aware_proxy else 0.072
                pr = (0.018 + disk_x_ext) if use_radius_aware_proxy else 0.032
                pen_w = np.maximum(np.abs(dx[:, 0]) - x_on, 0.0)
                d1 = np.sqrt((dx[:, 0] - 0.042) ** 2 + (dx[:, 2] - 0.114) ** 2)
                d2 = np.sqrt((dx[:, 0] + 0.038) ** 2 + (dx[:, 2] - 0.204) ** 2)
                cf_p = float(np.sum((pen_w + np.maximum(pr - d1, 0.0) + np.maximum(pr - d2, 0.0)) * 380.0))
                sep = float(max(0.0, min(np.min(x_on - np.abs(dx[:, 0])), min(np.min(d1 - pr), np.min(d2 - pr)))))
                pdir = torch.tensor([[1.0 if tip[0] >= 0 else -1.0, 0.0]])
            else:
                pp = d.xpos[pay_bid].astype(np.float32)
                dxy = np.linalg.norm(dx[:, :2] - pp[:2], axis=-1)
                inz = (np.abs(dx[:, 2] - pp[2]) < 0.036).astype(np.float32)
                cf_p = float(np.sum(np.maximum(0.038 - dxy, 0.0) * inz * 420.0))
                sep = 0.10
                dv = pp[:2] - tip[:2]
                pdir = torch.tensor([[dv[0] / max(float(np.linalg.norm(dv)), 1e-5), dv[1] / max(float(np.linalg.norm(dv)), 1e-5)]])
            cf_p = min(max(cf_p, 0.0), 30.0)
            cf_n = _sum_native_mujoco_contact_force(m, d, disk_gids)
            m_p = max(m_p, cf_p); m_n = max(m_n, cf_n)

            cf_used = cf_n if use_native_fb else cf_p
            f_dot = (cf_used - prev_f) / 0.01
            v_app = (prev_sep - sep) / 0.01
            prev_f, prev_sep = cf_used, sep
            obj_rel = (d.xpos[pay_bid, :2] - tgt[:2]).astype(np.float32) if pay_bid >= 0 else np.zeros(2, np.float32)
            obs = torch.cat([
                torch.from_numpy(tip).unsqueeze(0), torch.from_numpy(tgt).unsqueeze(0),
                torch.from_numpy(tgt - tip).unsqueeze(0), u_prev,
                sdxy.reshape(1, -1), sk / 6.0, torch.from_numpy(obj_rel).unsqueeze(0),
            ], dim=-1)
            with torch.no_grad():
                u_raw, _, _, _ = pol.get_action_and_value(obs, torch.zeros((1, 14)), deterministic=True)
            u_cmd, _ = cbf_cpu.filter_action(
                u_raw, u_prev, sdxy, sk, torch.tensor([cf_used]), pdir,
                contact_force_dot_N_s=torch.tensor([f_dot]),
                sep_dist_m=torch.tensor([sep]), approach_vel_m_s=torch.tensor([v_app]),
            )
            du_np = (u_cmd - u_prev).squeeze(0).numpy()
            u_prev = u_cmd.detach()
            u_np = u_cmd.squeeze(0).numpy()
            if adv:
                u_hz = np.tanh(u_hz + 2.0 * du_np - 1.5 * np.abs(du_np) * u_hz)
                u_eff = np.clip(act_scale * u_np * (1.0 - hyst_g * u_hz) - blash * np.sign(du_np) * (np.abs(du_np) > 0.005), 0.0, 1.25)
            else:
                u_eff = u_np
            d.ctrl[:] = u_eff
            d.xfrc_applied[:] = 0.0
            if adv and 50 <= st_i <= 68:
                d.xfrc_applied[tip_bid, 0] = 4.2
                d.xfrc_applied[tip_bid, 1] = -1.6
            for _ in range(5):
                mujoco.mj_step(m, d)
            if spec_env_mode == "fragile_slide":
                tgt[1] = -0.045 + 0.090 * ((st_i + 1) / 120.0)

            q2 = np.clip(d.qpos[j_start : j_start + 36], -0.55, 0.55).astype(np.float32)
            qs2 = torch.from_numpy(q2).view(1, 3, 6, 2)
            sdxy2 = torch.stack([qs2[:, :, :, 1].sum(dim=2), -qs2[:, :, :, 0].sum(dim=2)], dim=-1)
            k2 = float((torch.linalg.norm(sdxy2, dim=-1) / seg_lens).max().item())
            cf_n2 = _sum_native_mujoco_contact_force(m, d, disk_gids)
            m_n = max(m_n, cf_n2)
            m_k = max(m_k, k2)
            t_n = u_eff * cbf_cfg.tendon_gear_abs
            if np.any(t_n > cbf_cfg.T_max_N) or np.any(t_n < cbf_cfg.T_min_N * 0.4):
                vt_ep = True
            if k2 > cbf_cfg.kappa_max_inv_m:
                vk_ep = True
            if cf_n2 > cbf_cfg.F_safe_N:
                vf_ep = True
            min_d = min(min_d, float(np.linalg.norm(tgt - d.site_xpos[tip_sid])))
            if pay_bid >= 0:
                min_obj = min(min_obj, float(np.linalg.norm(d.xpos[pay_bid, :2] - tgt[:2])))

        ep_max_p.append(m_p); ep_max_n.append(m_n); ep_max_k.append(m_k)
        if vt_ep: n_tviol += 1
        if vk_ep: n_kviol += 1
        if vf_ep: n_fviol += 1
        t_ok = (min_obj < 0.035) if spec_env_mode == "coiling" else ((min_d < 0.030 and m_n >= 0.30) if spec_env_mode == "fragile_slide" else (min_d < 0.035))
        if t_ok and not (vt_ep or vk_ep or vf_ep):
            n_safe += 1

    return {
        "ep_max_p": ep_max_p, "ep_max_n": ep_max_n, "ep_max_k": ep_max_k,
        "n_fviol": n_fviol, "n_kviol": n_kviol, "n_tviol": n_tviol, "n_safe": n_safe,
    }


def _audit_native_cpu_240ep(
    spec: TDCRSpec, pol_gpu: AsymmetricActorCritic, cbf_cfg: TCCCBFConfig,
    adv: bool = True, task_label: str = "T4_AdversarialRealTwin", n_eps: int = 240,
    use_radius_aware_proxy: bool = True,
) -> Dict[str, Any]:
    """240-ep CPU MuJoCo 4.1.0 TRUE native mj_contactForce audit (parallelized cleanly over CPU cores!)."""
    xml = build_parametric_tdcr_mjcf(spec)
    state_dict_np = {k: v.detach().cpu().numpy() for k, v in pol_gpu.state_dict().items()}
    d_per_seg = spec.disks_per_segment
    seg_r = (spec.tendon_radii + [spec.tendon_radii[-1]] * spec.n_segments)[: spec.n_segments]
    disk_x_ext = np.array([seg_r[i // d_per_seg] + 0.005 for i in range(18)], dtype=np.float32)
    cbf_dict = dict(cbf_cfg.__dict__)
    n_workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    chunks = [list(c) for c in np.array_split(np.arange(n_eps), n_workers) if len(c) > 0]

    def _run_loop(use_native_fb: bool) -> Dict[str, Any]:
        tasks = [
            (xml, spec.env_mode, list(spec.segment_lengths), disk_x_ext, state_dict_np, cbf_dict, adv, use_native_fb, use_radius_aware_proxy, ch)
            for ch in chunks
        ]
        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
                parts = list(ex.map(_native_cpu_chunk_worker, tasks))
        else:
            parts = [_native_cpu_chunk_worker(t) for t in tasks]

        ep_max_p = [v for p in parts for v in p["ep_max_p"]]
        ep_max_n = [v for p in parts for v in p["ep_max_n"]]
        ep_max_k = [v for p in parts for v in p["ep_max_k"]]
        n_fviol = sum(p["n_fviol"] for p in parts)
        n_kviol = sum(p["n_kviol"] for p in parts)
        n_tviol = sum(p["n_tviol"] for p in parts)
        n_safe = sum(p["n_safe"] for p in parts)
        return {
            "n_episodes": n_eps,
            "native_force_viol_count": n_fviol,
            "native_force_viol_95ci": list(clopper_pearson_ci(n_fviol, n_eps)),
            "poststep_curv_viol_count": n_kviol,
            "poststep_curv_viol_pct": round(100.0 * n_kviol / n_eps, 2),
            "tension_viol_count": n_tviol,
            "native_safe_success_pct": round(100.0 * n_safe / n_eps, 2),
            "p95_proxy_N": round(float(np.percentile(ep_max_p, 95)), 3),
            "p95_native_N": round(float(np.percentile(ep_max_n, 95)), 3),
            "max_native_N": round(float(np.max(ep_max_n)), 3),
            "p95_kappa": round(float(np.percentile(ep_max_k, 95)), 3),
        }

    return {"proxy_loop": _run_loop(False), "native_loop": _run_loop(True)}


def run_r3_5_phase4_radius_aware_and_native(
    cbf_cfg: TCCCBFConfig, device: torch.device, partial_report: Optional[Dict[str, Any]] = None, out_path: Optional[Path] = None
) -> Dict[str, Any]:
    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    morphs = [
        ("Uniform_Medium", 0.60, 0.60, 0.60, 0.100, 0.100, 0.01100, 0.01300),
        ("Phase3_Default_Taper", 0.85, 0.55, 0.36, 0.100, 0.100, 0.01000, 0.01200),
        ("NSGA2_Trial_34_NominalPeak", 1.1900, 0.2759, 0.5408, 0.1286, 0.1213, 0.01125, 0.01300),
        ("NSGA2_Trial_01_InvertedTaper", 0.4680, 1.0205, 0.5408, 0.1170, 0.0881, 0.01088, 0.01300),
        ("NSGA2_Trial_05_MonotonicTaper", 1.2173, 0.8146, 0.5142, 0.0980, 0.0854, 0.01155, 0.01300),
        ("NSGA2_Trial_12_MonotonicTaper24", 1.1900, 0.7380, 0.2690, 0.1000, 0.0700, 0.01232, 0.01300),
        ("AdvNSGA2_Trial_01_ShockOpt", 1.1790, 0.4136, 0.7393, 0.1220, 0.0921, 0.01385, 0.01300),
    ]

    if partial_report is not None and "r3_5_phase4_radius_aware_and_native" in partial_report:
        out: Dict[str, Any] = partial_report["r3_5_phase4_radius_aware_and_native"]
    else:
        out = {"seeds": seeds, "morphologies": {}, "wilcoxon_heldout9_vs_uniform": {}}
    for mname, k1, k2, k3, l1, l2, rd, rp in morphs:
        if mname in out["morphologies"]:
            print(f"[R3-5 SKIP CACHED] {mname}")
            continue
        l3 = round(max(0.05, 0.30 - l1 - l2), 4)
        rm = round(0.5 * (rp + rd), 5)
        damp = [0.048, 0.034, 0.024] if mname == "Phase3_Default_Taper" else [max(0.025, k1 * 0.056), max(0.020, k2 * 0.056), max(0.016, k3 * 0.056)]
        spec_t1 = TDCRSpec(
            n_segments=3, disks_per_segment=6, segment_lengths=[l1, l2, l3],
            tendons_per_segment=3, tendon_radii=[rp, rm, rd],
            segment_stiffness=[k1, k2, k3], segment_damping=damp,
            contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
            dt=0.002, iterations=40, tendon_gear=-16.0, env_mode="tunnel",
        )
        spec_t3 = TDCRSpec(
            n_segments=3, disks_per_segment=6, segment_lengths=[l1, l2, l3],
            tendons_per_segment=3, tendon_radii=[rp, rm, rd],
            segment_stiffness=[k1, k2, k3], segment_damping=damp,
            contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
            dt=0.002, iterations=40, tendon_gear=-16.0, env_mode="fragile_slide",
        )
        env_t1 = RadiusAwareOODEnv("T1_ConfinedBracing", n_envs=256, spec=spec_t1, cbf_cfg=cbf_cfg, device=device, seed=42)
        env_t3 = RadiusAwareOODEnv("T3_FragileWallSliding", n_envs=256, spec=spec_t3, cbf_cfg=cbf_cfg, device=device, seed=42)
        env_t4 = RadiusAwareOODEnv("T4_AdversarialRealTwin", n_envs=256, spec=spec_t3, cbf_cfg=cbf_cfg, device=device, seed=999)

        runs = []
        pol3_seed43 = None
        for sd in seeds:
            env_t1.clear_custom_ood()
            env_t1.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            pol1 = train_ppo_gpu(env_t1, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
            env_t1.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            m1 = evaluate_policy_rollout(env_t1, pol1, apply_cbf=True, robust_cbf=True)

            env_t3.clear_custom_ood()
            env_t3.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            pol3 = train_ppo_gpu(env_t3, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
            if sd == 43:
                pol3_seed43 = pol3
            env_t3.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            m3 = evaluate_policy_rollout(env_t3, pol3, apply_cbf=True, robust_cbf=True)

            # Standard T4 (4.2, -1.6) N at rho<=1.24 (radius-aware!)
            env_t4.clear_custom_ood()
            env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
            m4 = evaluate_policy_rollout(env_t4, pol3, apply_cbf=True, robust_cbf=True)

            # Held-out OOD Shock #1: Severe (5.2, -1.98) N [||F||=5.56 N], rho<=1.40
            m_ood52 = _eval_custom_shock_gpu(env_t4, pol3, 5.2, -1.98, 0.70, 1.40, 0.34, 0.042, sd + 3000)
            # Held-out OOD Shock #2: Cross-Axis (+3.5, +3.2) N [||F||=4.74 N, opposite +Y along thin capsule axis!], rho<=1.24
            m_oodxy = _eval_custom_shock_gpu(env_t4, pol3, 3.5, +3.2, 0.78, 1.24, 0.28, 0.032, sd + 4000)

            runs.append({
                "seed": sd,
                "t1_safe": m1["safe_success_pct"],
                "t3_safe": m3["safe_success_pct"],
                "comb_t1_t3": round(0.5 * (m1["safe_success_pct"] + m3["safe_success_pct"]), 2),
                "t4_safe": m4["safe_success_pct"],
                "t4_task": m4["task_success_pct"],
                "t4_curv_viol": m4["curvature_viol_pct"],
                "t4_force_viol": m4["iso_force_viol_pct"],
                "t4_any_viol": m4["any_violation_pct"],
                "t4_p95_force": m4["p95_contact_force_N"],
                "t4_p95_kappa": m4["p95_curvature_inv_m"],
                "all3_safe": round((m1["safe_success_pct"] + m3["safe_success_pct"] + m4["safe_success_pct"]) / 3.0, 2),
                "ood_5p2N_safe": m_ood52["safe_success_pct"],
                "ood_5p2N_any_viol": m_ood52["any_viol_pct"],
                "ood_crossaxis_safe": m_oodxy["safe_success_pct"],
                "ood_crossaxis_any_viol": m_oodxy["any_viol_pct"],
            })
            del pol1
            if sd != 43:
                del pol3

        # 240-ep TRUE native mj_contactForce audit on strictly held-out Seed-43 policy!
        assert pol3_seed43 is not None
        native_240 = _audit_native_cpu_240ep(spec_t3, pol3_seed43, cbf_cfg, adv=True, task_label=f"{mname}_T4", n_eps=240, use_radius_aware_proxy=True)
        del pol3_seed43, env_t1, env_t3, env_t4
        gc.collect()
        torch.cuda.empty_cache()

        def _pack(rsub):
            return {
                "n_seeds": len(rsub),
                "comb_t1_t3": _iqm_ci([r["comb_t1_t3"] for r in rsub]),
                "t4_safe": _iqm_ci([r["t4_safe"] for r in rsub]),
                "t4_task_mean": round(float(np.mean([r["t4_task"] for r in rsub])), 2),
                "t4_curv_viol_mean": round(float(np.mean([r["t4_curv_viol"] for r in rsub])), 2),
                "t4_force_viol_mean": round(float(np.mean([r["t4_force_viol"] for r in rsub])), 2),
                "t4_any_viol_mean": round(float(np.mean([r["t4_any_viol"] for r in rsub])), 2),
                "t4_p95_force_mean": round(float(np.mean([r["t4_p95_force"] for r in rsub])), 3),
                "t4_p95_kappa_mean": round(float(np.mean([r["t4_p95_kappa"] for r in rsub])), 3),
                "all3_safe": _iqm_ci([r["all3_safe"] for r in rsub]),
                "ood_5p2N_safe": _iqm_ci([r["ood_5p2N_safe"] for r in rsub]),
                "ood_5p2N_viol_mean": round(float(np.mean([r["ood_5p2N_any_viol"] for r in rsub])), 2),
                "ood_crossaxis_safe": _iqm_ci([r["ood_crossaxis_safe"] for r in rsub]),
                "ood_crossaxis_viol_mean": round(float(np.mean([r["ood_crossaxis_any_viol"] for r in rsub])), 2),
            }

        runs_heldout9 = [r for r in runs if r["seed"] != 42]
        out["morphologies"][mname] = {
            "params": {"k": [k1, k2, k3], "l": [l1, l2, l3], "r_prox": rp, "r_dist": rd},
            "all10_seeds_42_51": _pack(runs),
            "strict_heldout9_seeds_43_51": _pack(runs_heldout9),
            "native_cpu_240ep_seed43_T4": native_240,
            "per_seed": runs,
        }
        s9 = out["morphologies"][mname]["strict_heldout9_seeds_43_51"]
        nv = native_240["proxy_loop"]
        print(
            f"[R3-5 RadiusAware {mname}] HeldOut9: T4={s9['t4_safe']['iqm']}% (F_v={s9['t4_force_viol_mean']}%, K_v={s9['t4_curv_viol_mean']}%) "
            f"| OOD_5.2N={s9['ood_5p2N_safe']['iqm']}% | OOD_Cross={s9['ood_crossaxis_safe']['iqm']}% "
            f"| Native240: F_viol={nv['native_force_viol_count']}/240 (p95={nv['p95_native_N']}N, max={nv['max_native_N']}N, K_viol={nv['poststep_curv_viol_pct']}%)"
        )
        if partial_report is not None and out_path is not None:
            partial_report["r3_5_phase4_radius_aware_and_native"] = out
            _save_partial(out_path, partial_report)

    # Paired two-sided Wilcoxon on strictly held-out 9 seeds (43..51) vs Uniform_Medium
    u9 = [r for r in out["morphologies"]["Uniform_Medium"]["per_seed"] if r["seed"] != 42]
    for mname in out["morphologies"]:
        if mname == "Uniform_Medium":
            continue
        m9 = [r for r in out["morphologies"][mname]["per_seed"] if r["seed"] != 42]
        out["wilcoxon_heldout9_vs_uniform"][mname] = {
            "t4_safe": two_sided_wilcoxon([r["t4_safe"] for r in m9], [r["t4_safe"] for r in u9]),
            "all3_safe": two_sided_wilcoxon([r["all3_safe"] for r in m9], [r["all3_safe"] for r in u9]),
            "ood_5p2N_safe": two_sided_wilcoxon([r["ood_5p2N_safe"] for r in m9], [r["ood_5p2N_safe"] for r in u9]),
            "ood_crossaxis_safe": two_sided_wilcoxon([r["ood_crossaxis_safe"] for r in m9], [r["ood_crossaxis_safe"] for r in u9]),
        }

    return out


# =============================================================================
# R3-6: 10-Seed R2-1A (P0 vs B4_Matched OOD) + N31 Post-Step Curvature Native Check
# =============================================================================
def run_r3_6_ood_10seed_and_n31_check(root: Path, cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    seeds = [42, 102, 202, 302, 402, 502, 602, 702, 802, 902]
    eval_seeds = [1001 + i for i in range(10)]
    regimes = [
        ("Nominal_T3_rho100", False, 1.00, 1.00, 0.00, 0.000, 0.0),
        ("DesignBound_T4_rho124", True, 0.78, 1.24, 0.28, 0.032, 4.2),
        ("OOD_BeyondBound_rho130_4p6N", True, 0.74, 1.30, 0.30, 0.036, 4.6),
        ("OOD_Severe_rho140_5p2N", True, 0.70, 1.40, 0.34, 0.042, 5.2),
    ]
    env_tr = OODGPUWarpTDCREnv("T3_FragileWallSliding", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=42)
    env_ev = OODGPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999)

    p0_pols, b4m_pols = [], []
    for sd in seeds:
        env_tr.clear_custom_ood()
        env_tr.configure_regime(use_resdr=True, adversarial=False, seed=sd)
        p0_pols.append(train_ppo_gpu(env_tr, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd))
        env_tr.configure_regime(use_resdr=False, adversarial=False, seed=sd)
        b4m_pols.append(train_ppo_gpu(env_tr, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd))

    ood_out: Dict[str, Any] = {"seeds": seeds, "regimes": {}}
    for rname, adv, rlo, rhi, hhi, bhi, sh_N in regimes:
        p0_s, b4_s, p0_t, p0_k, p0_f, b4_t, b4_k, b4_f = [], [], [], [], [], [], [], []
        for idx in range(len(seeds)):
            rp = _eval_ood_regime(env_ev, p0_pols[idx], sh_N, rlo, rhi, hhi, bhi, [eval_seeds[idx]], adversarial=adv)
            rb = _eval_ood_regime(env_ev, b4m_pols[idx], sh_N, rlo, rhi, hhi, bhi, [eval_seeds[idx]], adversarial=adv)
            p0_s.append(rp["safe_success"]["mean"]); b4_s.append(rb["safe_success"]["mean"])
            p0_t.append(rp["tension_viol_mean"]); p0_k.append(rp["curv_viol_mean"]); p0_f.append(rp["force_viol_mean"])
            b4_t.append(rb["tension_viol_mean"]); b4_k.append(rb["curv_viol_mean"]); b4_f.append(rb["force_viol_mean"])
        ood_out["regimes"][rname] = {
            "P0_ResDR_rho124": {
                "safe_success": _iqm_ci(p0_s),
                "tension_viol_mean": round(float(np.mean(p0_t)), 2),
                "curv_viol_mean": round(float(np.mean(p0_k)), 2),
                "force_viol_mean": round(float(np.mean(p0_f)), 2),
                "per_seed": p0_s,
            },
            "B4_MatchedRho124_NoResDR": {
                "safe_success": _iqm_ci(b4_s),
                "tension_viol_mean": round(float(np.mean(b4_t)), 2),
                "curv_viol_mean": round(float(np.mean(b4_k)), 2),
                "force_viol_mean": round(float(np.mean(b4_f)), 2),
                "per_seed": b4_s,
            },
            "paired_wilcoxon_P0_vs_B4Matched": two_sided_wilcoxon(p0_s, b4_s),
        }
        w = ood_out["regimes"][rname]["paired_wilcoxon_P0_vs_B4Matched"]
        print(
            f"[R3-6 10-Seed OOD {rname}] P0={ood_out['regimes'][rname]['P0_ResDR_rho124']['safe_success']['mean']}% "
            f"(T={np.mean(p0_t):.1f}%) vs B4M={ood_out['regimes'][rname]['B4_MatchedRho124_NoResDR']['safe_success']['mean']}% "
            f"(T={np.mean(b4_t):.1f}%) | diff={w['mean_diff_pp']}pp ({w['wins_a_over_b']}/10, p_two={w['wilcoxon_p_two_sided']})"
        )

    # Also run N31 fix: 240-ep native mj_contactForce with POST-STEP curvature & full GPU-matched random T4 drift on P0 seed 42!
    spec_t4_def = TDCRSpec(
        n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
        tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
        segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
        contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
        dt=0.002, iterations=40, tendon_gear=-16.0, env_mode="fragile_slide",
    )
    n31_t4 = _audit_native_cpu_240ep(spec_t4_def, p0_pols[0], cbf_cfg, adv=True, task_label="P0_Default_T4_FullRandDR", n_eps=240, use_radius_aware_proxy=False)
    print(f"[R3-6 N31 Full-RandDR T4 Native240] proxy_loop={n31_t4['proxy_loop']} | native_loop={n31_t4['native_loop']}")

    del env_tr, env_ev, p0_pols, b4m_pols
    gc.collect()
    torch.cuda.empty_cache()
    return {"ood_10seed_P0_vs_B4Matched": ood_out, "n31_full_rand_dr_T4_native240": n31_t4}


def run_all_r3(drive_root: str | Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(drive_root)
    out_dir = root / "rebuttal_r3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "r3_forensic_fixes_report.json"
    wf_path = out_dir / "r3_waveforms_v4.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cbf_cfg = TCCCBFConfig()

    report: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {
        "module": "R3_Forensic_Verification_and_Fixes_v4.0"
    }

    if "r3_1_arc_and_d1_metadata" not in report:
        print("=== [1/6] R3-1: Study 1A Exact ref_arc Check + D1 Primary Metadata ===")
        report["r3_1_arc_and_d1_metadata"] = run_r3_1_arc_and_d1_metadata(root)
        _save_partial(out_path, report)

    if "r3_2_study1d_active_contact" not in report:
        print("=== [2/6] R3-2: Study 1D Active-Contact 4,096W GPU Scaling ===")
        report["r3_2_study1d_active_contact"] = run_r3_2_study1d_active_contact()
        _save_partial(out_path, report)

    if "r3_3_phase2_ols_and_matched_gru" not in report:
        print("=== [3/6] R3-3: Phase 2 Exact OLS M0 + Capacity/Loss-Matched M2 + True D3 Loop ===")
        r33 = run_r3_3_phase2_ols_matched_and_waveforms(root, device)
        wf_path.write_text(json.dumps(r33["waveforms_v4"], separators=(",", ":")), encoding="utf-8")
        report["r3_3_phase2_ols_and_matched_gru"] = r33["benchmarks"]
        report["r3_3_waveforms_summary"] = {
            "path": str(wf_path),
            "bytes": wf_path.stat().st_size,
            "d3_loop_u_range": [
                r33["waveforms_v4"]["D3_pneumatic_loop"]["u_min"],
                r33["waveforms_v4"]["D3_pneumatic_loop"]["u_max"],
            ],
            "d3_loop_len": r33["waveforms_v4"]["D3_pneumatic_loop"]["window_len"],
        }
        _save_partial(out_path, report)

    if "r3_4_boxclip_baseline_10seed" not in report:
        print("=== [4/6] R3-4: 10-Seed Action-Box + Slew-Clip Baseline (B6_BoxClip_PPO) ===")
        report["r3_4_boxclip_baseline_10seed"] = run_r3_4_boxclip_baseline_10seed(cbf_cfg, device)
        _save_partial(out_path, report)

    if (
        "r3_5_phase4_radius_aware_and_native" not in report
        or len(report["r3_5_phase4_radius_aware_and_native"].get("wilcoxon_heldout9_vs_uniform", {})) < 6
    ):
        print("=== [5/6] R3-5: Radius-Aware Phase 4 Audit + Held-Out OOD Shocks + 240-Ep Native Force ===")
        report["r3_5_phase4_radius_aware_and_native"] = run_r3_5_phase4_radius_aware_and_native(cbf_cfg, device, report, out_path)
        _save_partial(out_path, report)

    if "r3_6_ood_10seed_and_n31_check" not in report:
        print("=== [6/6] R3-6: 10-Seed P0 vs B4_Matched OOD + N31 Full-RandDR Native 240-Ep Audit ===")
        report["r3_6_ood_10seed_and_n31_check"] = run_r3_6_ood_10seed_and_n31_check(root, cbf_cfg, device)
        _save_partial(out_path, report)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _save_partial(out_path, report)
    print(f"=== R3 FORENSIC SUITE COMPLETE ({report['elapsed_sec']}s) -> {out_path} ===")
    return report


if __name__ == "__main__":
    run_all_r3(os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR"))
