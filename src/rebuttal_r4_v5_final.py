"""Overnight v5.0.0 Submission-Ready Verification & Confound-Elimination Suite (R4-1 through R4-6).

Directly resolves EVERY Tier-2 compute recommendation from Claude Opus 5.5 Round 4
in one resumable, incrementally checkpointed GPU/CPU suite:

  - R4-1 (e4 + e6): Multi-threaded CPU baseline (`mujoco.rollout` + ThreadPool check, 1/4/8/12 threads)
      across all 4 Study 1D models so GPU 4,096W speedups are benchmarked against BOTH 1-thread
      and multi-thread CPU, PLUS exact CPU-vs-GPU reproduction of the aggressive S-bend self-contact
      float32 NaN boundary on `3seg_18disk_9tendon_free`.
  - R4-2 (e5): Phase 2 per-trial AND per-seed export on D1 Tension (all 4 test trials x 3 seeds),
      D1 FBG Curvature (all 4 test trials x 3 seeds), and D3 Pneumatic (3 seeds), PLUS direct
      extraction of fitted `M3_PI_ResTDCR` Bouc-Wen hysteresis parameters (`A, beta, gamma, scale,
      bw_gate`, empirical transmission gain ratio `rho`, and hysteresis loop fraction) mapping
      Phase 2 real-hardware physics directly into Phase 3 ResDR ranges.
  - R4-3 (e1 + b):
      (A) 10-seed `B6_BoxClip_MatchedReward` across T1-T4 (40 runs) using `BoxSlewOnlyFilter`
          WITH P0's EXACT reward shaping (`-0.35 ||u_clip - u_nom||^2 - 1.8 v_f - 1.5 f_margin_excess`),
          isolating KKT-CBF + SSM cleanly from box+slew clipping with ZERO reward confound.
      (B) 10-seed `P0_Adaptive_MatchedReward` across T1-T4 (40 runs) using `AdaptiveISSfTCCCBFFilter`
          WITH P0's EXACT `-1.5 f_margin_excess` penalty (NO `+1.5` cancellation!), isolating online
          load-cell `rho_hat` adaptation cleanly from reward shaping.
  - R4-4 (e2): 10-seed retrained causal ablations (`A0_Full`, `A2_Cosine`, `A3_ActiveRetract`,
      `A4_NoDeadzoneSSM`) trained from scratch on T3 and evaluated on BOTH T3 & T4, logging EVERY
      per-seed T3 and T4 value + paired two-sided Wilcoxon & Holm-Bonferroni tests vs. A0.
  - R4-5 (e3): Forensic paired GPU-vs-CPU parity diagnostic on IDENTICAL 240 target draws for
      Seed-42 P0 across T1, T2, T3 (testing GPU `nconmax=24/njmax=96` vs `nconmax=64/njmax=256`,
      and CPU unclipped vs clipped `qpos`), resolving the exact root cause of the GPU-vs-CPU gap.
  - R4-6 ((a) Radius-Aware Adv-NSGA-II + Multi-Seed Native Verification):
      Runs 24-trial adversarial-in-the-loop NSGA-II with `RadiusAwareOODEnv` inside the search loop,
      confirms its best non-degenerate knee across strictly held-out Seeds 43-51 (n=9) and 42-51 (n=10)
      on T1, T3, T4, OOD 5.56 N, and OOD Cross-Axis, PLUS 3-seed (Seeds 43, 44, 45 x 240 = 720 eps each)
      TRUE native `mj_contactForce` verification on `Uniform_Medium`, `Phase3_Default_Taper`, and
      `RadAwareAdvNSGA2_Best` to test solver-divergence beyond a single policy seed.
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import mujoco_warp as mjw
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import warp as wp
from scipy import stats

from src.hardening_h2_cbf_and_contact_audit import (
    AblatedTCCCBFFilter,
    AdaptiveISSfTCCCBFFilter,
    _sum_native_mujoco_contact_force,
)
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
    clopper_pearson_ci,
    two_sided_wilcoxon,
)
from src.rebuttal_r3_forensic_fixes import (
    M2MatchedCapacityGRU,
    RadiusAwareOODEnv,
    _audit_native_cpu_240ep,
    _eval_custom_shock_gpu,
    _fit_eval_ols_exact,
)
from src.tcc_cbf_filter import TCCCBFConfig, VectorizedTCCCBFFilter
from src.tdcr_multibot_models import TDCRSpec, build_parametric_tdcr_mjcf

wp.config.log_level = wp.LOG_WARNING
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _save_partial(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    """Apply Holm-Bonferroni step-down adjustment to a dictionary of raw two-sided p-values."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = float(f"{running_max:.5g}")
    return adj


# =============================================================================
# R4-1 (e4 + e6): Multi-Threaded CPU Baseline (mujoco.rollout) + Aggressive S-Bend NaN Audit
# =============================================================================
def _cpu_proc_rollout_worker(args: Tuple[str, np.ndarray, int, int, int]) -> int:
    xml, ctrl_vec, settle_steps, bench_steps, n_worlds = args
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    tot = 0
    for _ in range(n_worlds):
        mujoco.mj_resetData(m, d)
        for _ in range(settle_steps + bench_steps):
            d.ctrl[:] = ctrl_vec
            mujoco.mj_step(m, d)
        tot += bench_steps
    return tot


def run_r4_1_multithread_cpu_and_nan_boundary(root: Path) -> Dict[str, Any]:
    configs = [
        (
            "1seg_10disk_wall",
            TDCRSpec(
                n_segments=1, disks_per_segment=10, segment_lengths=[0.20],
                tendons_per_segment=4, tendon_radii=[0.012], segment_stiffness=[0.45],
                segment_damping=[0.015], contact_geom="capsule", env_mode="wall",
            ),
            np.array([0.85, 0.20, 0.05, 0.05], dtype=np.float64),
        ),
        (
            "3seg_18disk_9tendon_free",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                tendon_gear=-16.0, contact_geom="capsule", env_mode="free", iterations=40,
            ),
            np.array([0.24, 0.16, 0.16, 0.16, 0.24, 0.16, 0.22, 0.16, 0.16], dtype=np.float64),
        ),
        (
            "3seg_18disk_9tendon_tunnel",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                tendon_gear=-16.0, contact_geom="capsule", env_mode="tunnel",
            ),
            np.array([0.55, 0.08, 0.08, 0.55, 0.08, 0.08, 0.55, 0.08, 0.08], dtype=np.float64),
        ),
        (
            "3seg_18disk_9spool_v41",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
                contact_geom="capsule", use_spools=True, env_mode="free",
            ),
            np.array([0.65, -0.10, -0.10, -0.10, 0.55, -0.10, 0.65, -0.10, -0.10], dtype=np.float64),
        ),
    ]

    # Reference 4,096W GPU throughput from verified R3-2 report (if available, else re-measure)
    gpu_ref: Dict[str, float] = {}
    r3_path = root / "rebuttal_r3" / "r3_forensic_fixes_report.json"
    if r3_path.exists():
        r3d = json.loads(r3_path.read_text(encoding="utf-8"))
        for row in r3d.get("r3_2_study1d_active_contact", {}).get("active_contact_scaling", []):
            if row["nworld"] == 4096:
                gpu_ref[row["model"]] = float(row["gpu_sps"])

    n_cpus = int(os.cpu_count() or 1)
    thread_counts = sorted(list({1, min(4, n_cpus), min(8, n_cpus), min(12, n_cpus), n_cpus}))
    settle_steps, bench_steps = 120, 200
    n_batch_worlds = max(48, 4 * n_cpus)

    has_mj_rollout = False
    try:
        from mujoco import rollout as mj_rollout
        has_mj_rollout = True
    except Exception:
        mj_rollout = None

    rows = []
    for label, spec, ctrl_vec in configs:
        xml = build_parametric_tdcr_mjcf(spec)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)

        # Settle to active-contact steady state and extract exact initial_state for rollout
        for _ in range(settle_steps):
            d.ctrl[:] = ctrl_vec
            mujoco.mj_step(m, d)
        state_size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        init_st = np.zeros(state_size, dtype=np.float64)
        mujoco.mj_getState(m, d, init_st, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        # Single-thread baseline
        t0 = time.perf_counter()
        for _ in range(bench_steps * 8):
            d.ctrl[:] = ctrl_vec
            mujoco.mj_step(m, d)
        cpu_1t_sps = (bench_steps * 8) / max(time.perf_counter() - t0, 1e-9)

        # Native C++ multi-threaded mujoco.rollout (releases GIL cleanly across CPU cores!)
        mt_results: Dict[str, Any] = {}
        init_batch = np.tile(init_st[None, :], (n_batch_worlds, 1))
        ctrl_batch = np.tile(ctrl_vec[None, None, :], (n_batch_worlds, bench_steps, 1))

        for nt in thread_counts:
            if has_mj_rollout and nt > 1:
                try:
                    data_pool = [mujoco.MjData(m) for _ in range(nt)]
                    # Warmup
                    mj_rollout.rollout(m, data_pool, init_batch[:nt], ctrl_batch[:nt, :10])
                    ts = time.perf_counter()
                    mj_rollout.rollout(m, data_pool, init_batch, ctrl_batch)
                    el = time.perf_counter() - ts
                    sps_mt = (n_batch_worlds * bench_steps) / max(el, 1e-9)
                    mt_results[f"rollout_{nt}threads_sps"] = round(sps_mt, 1)
                except Exception as exc:
                    mt_results[f"rollout_{nt}threads_err"] = str(exc)[:120]

            # Also verify ThreadPoolExecutor (mujoco.mj_step releases GIL in C)
            if nt > 1:
                def _run_t(n_w: int) -> int:
                    dl = mujoco.MjData(m)
                    for _ in range(n_w):
                        mujoco.mj_setState(m, dl, init_st, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                        for _ in range(bench_steps):
                            dl.ctrl[:] = ctrl_vec
                            mujoco.mj_step(m, dl)
                    return n_w * bench_steps
                per_t = [n_batch_worlds // nt + (1 if i < (n_batch_worlds % nt) else 0) for i in range(nt)]
                ts = time.perf_counter()
                with ThreadPoolExecutor(max_workers=nt) as ex:
                    tot_s = sum(ex.map(_run_t, per_t))
                el = time.perf_counter() - ts
                mt_results[f"threadpool_{nt}threads_sps"] = round(tot_s / max(el, 1e-9), 1)

        # Best multi-threaded CPU throughput achieved on this host
        mt_sps_vals = [v for k, v in mt_results.items() if k.endswith("_sps")]
        best_mt_sps = max(mt_sps_vals) if mt_sps_vals else cpu_1t_sps

        # Re-measure 4,096W GPU if not cached
        gpu_4096_sps = gpu_ref.get(label)
        if gpu_4096_sps is None and torch.cuda.is_available():
            w_model = mjw.put_model(m)
            mujoco.mj_resetData(m, d)
            w_data = mjw.put_data(m, d, nworld=4096, nconmax=32, njmax=128)
            wp.copy(w_data.ctrl, wp.array(np.tile(ctrl_vec.astype(np.float32)[None, :], (4096, 1)), dtype=wp.float32, device=w_data.ctrl.device))
            mjw.step(w_model, w_data)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mjw.step(w_model, w_data)
            for _ in range(settle_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            ts = time.perf_counter()
            for _ in range(bench_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            gpu_4096_sps = (4096 * bench_steps) / max(time.perf_counter() - ts, 1e-9)

        row = {
            "model": label,
            "host_logical_cpus": n_cpus,
            "n_batch_worlds": n_batch_worlds,
            "cpu_1thread_sps": round(cpu_1t_sps, 1),
            "best_multithread_cpu_sps": round(best_mt_sps, 1),
            "multithread_scaling_vs_1t": round(best_mt_sps / max(cpu_1t_sps, 1e-9), 2),
            "gpu_4096w_sps": round(float(gpu_4096_sps or 0.0), 1),
            "gpu_speedup_vs_1thread_cpu": round(float(gpu_4096_sps or 0.0) / max(cpu_1t_sps, 1e-9), 2),
            "gpu_speedup_vs_best_mt_cpu": round(float(gpu_4096_sps or 0.0) / max(best_mt_sps, 1e-9), 2),
            "multithread_breakdown": mt_results,
        }
        rows.append(row)
        print(
            f"[R4-1 {label}] 1T={cpu_1t_sps:.0f} sps | BestMT({n_cpus}c)={best_mt_sps:.0f} sps ({row['multithread_scaling_vs_1t']}x) "
            f"| GPU4096={row['gpu_4096w_sps']/1e6:.3f}M sps -> {row['gpu_speedup_vs_1thread_cpu']}x (1T), {row['gpu_speedup_vs_best_mt_cpu']}x (MT)"
        )

    # e6: Explicitly reproduce the aggressive S-bend self-contact NaN boundary on CPU float64 vs GPU float32
    spec_free = configs[1][1]
    xml_f = build_parametric_tdcr_mjcf(spec_free)
    m_f = mujoco.MjModel.from_xml_string(xml_f)
    agg_cmds = {
        "bounded_asymmetric_sbend": np.array([0.24, 0.16, 0.16, 0.16, 0.24, 0.16, 0.22, 0.16, 0.16], dtype=np.float64),
        "aggressive_sbend_0p65": np.array([0.65, 0.05, 0.05, 0.05, 0.65, 0.05, 0.65, 0.05, 0.05], dtype=np.float64),
    }
    nan_audit = {}
    for cname, cvec in agg_cmds.items():
        df = mujoco.MjData(m_f)
        cpu_ncons, cpu_nan = [], False
        for _ in range(320):
            df.ctrl[:] = cvec
            mujoco.mj_step(m_f, df)
            cpu_ncons.append(int(df.ncon))
            if np.isnan(df.qpos).any():
                cpu_nan = True
                break
        gpu_nans, gpu_w0_ncon = -1, -1
        if torch.cuda.is_available():
            wm = mjw.put_model(m_f)
            mujoco.mj_resetData(m_f, df)
            wd = mjw.put_data(m_f, df, nworld=256, nconmax=32, njmax=128)
            wp.copy(wd.ctrl, wp.array(np.tile(cvec.astype(np.float32)[None, :], (256, 1)), dtype=wp.float32, device=wd.ctrl.device))
            mjw.step(wm, wd)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mjw.step(wm, wd)
            for _ in range(320):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            gpu_nans = int(np.isnan(wd.qpos.numpy()).sum())
            try:
                d_chk = mujoco.MjData(m_f)
                mjw.get_data_into(d_chk, m_f, wd)
                gpu_w0_ncon = int(d_chk.ncon)
            except Exception:
                pass
        nan_audit[cname] = {
            "ctrl": [float(x) for x in cvec],
            "cpu_float64_nan": cpu_nan,
            "cpu_float64_max_ncon": int(max(cpu_ncons)) if cpu_ncons else 0,
            "cpu_float64_mean_ncon": round(float(np.mean(cpu_ncons)), 2) if cpu_ncons else 0.0,
            "gpu_float32_256w_nan_count": gpu_nans,
            "gpu_float32_w0_ncon": gpu_w0_ncon,
        }
        print(f"[R4-1 e6 NaN-Boundary {cname}] {nan_audit[cname]}")

    return {
        "host_logical_cpus": n_cpus,
        "has_mujoco_rollout": has_mj_rollout,
        "study1d_multithread_cpu_comparison": rows,
        "free_model_self_contact_nan_boundary": nan_audit,
    }


# =============================================================================
# R4-2 (e5): Phase 2 Per-Trial & Per-Seed Export + Fitted Bouc-Wen -> ResDR Derivation
# =============================================================================
def _train_eval_p2_detailed(
    model_name: str,
    X_tr: List[np.ndarray], Y_tr: List[np.ndarray],
    X_va: List[np.ndarray], Y_va: List[np.ndarray],
    X_te: List[np.ndarray], Y_te: List[np.ndarray],
    te_ids: List[str],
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
        lam_d, lam_r = 0.025, 0.0
    elif model_name == "M3_PI_ResTDCR":
        model = M3PIResTDCR(in_d, out_d, n_bw_elements=2, hidden=112).to(device)
        lam_d, lam_r = 0.025, 2e-4
    else:
        raise ValueError(model_name)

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

    per_trial = []
    all_err = []
    comp_stats: Optional[Dict[str, Any]] = None
    bw_comp_list, nom_comp_list, res_comp_list, y_true_list = [], [], [], []
    with torch.no_grad():
        for tid, Xt, Yt in zip(te_ids, X_te, Y_te):
            xn = torch.from_numpy(((Xt - x_mu) / x_sd).astype(np.float32)).unsqueeze(0).to(device)
            if isinstance(model, M3PIResTDCR):
                c = model.forward_with_components(xn)
                yh = c["y_hat"].squeeze(0).cpu().numpy() * y_sd + y_mu
                # Component contributions in physical units (scaled by y_sd)
                nom_comp_list.append(c["y_nom"].squeeze(0).cpu().numpy() * y_sd + y_mu)
                bw_comp_list.append(c["y_bw_lin"].squeeze(0).cpu().numpy() * y_sd)
                res_comp_list.append(c["y_res"].squeeze(0).cpu().numpy() * y_sd)
                y_true_list.append(Yt)
            else:
                yh = model(xn).squeeze(0).cpu().numpy() * y_sd + y_mu
            err = yh - Yt
            all_err.append(err)
            per_trial.append({
                "trial_id": tid,
                "n_samples": int(len(Yt)),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
                "mae": round(float(np.mean(np.abs(err))), 5),
            })

    if isinstance(model, M3PIResTDCR):
        import torch.nn.functional as F
        A_v = F.softplus(model.bw.raw_A).detach().cpu().numpy()
        beta_v = F.softplus(model.bw.raw_beta).detach().cpu().numpy()
        gamma_v = F.softplus(model.bw.raw_gamma).detach().cpu().numpy()
        scale_v = (F.softplus(model.bw.raw_scale) + 0.15).detach().cpu().numpy()
        bw_gate_v = torch.sigmoid(model.bw_gate).detach().cpu().numpy()
        du_gate_v = torch.sigmoid(model.du_gate).detach().cpu().numpy()

        yt_all = np.vstack(y_true_list)
        yn_all = np.vstack(nom_comp_list)
        yb_all = np.vstack(bw_comp_list)
        yr_all = np.vstack(res_comp_list)
        y_dyn_all = yb_all + yr_all
        # Physical amplitude & gain-drift derivation for Phase 3 ResDR!
        y_span = float(np.percentile(np.abs(yt_all), 95))
        bw_lin_p95 = float(np.percentile(np.abs(yb_all), 95))
        res_p95 = float(np.percentile(np.abs(yr_all), 95))
        dyn_p95 = float(np.percentile(np.abs(y_dyn_all), 95))
        # Empirical multiplicative transmission gain ratio rho = y_true / y_nom on active loading (>20% span)
        mask_act = np.abs(yn_all) > max(0.20 * y_span, 0.5)
        if np.any(mask_act):
            ratios = yt_all[mask_act] / yn_all[mask_act]
            rho_p05 = float(np.percentile(ratios, 5))
            rho_p50 = float(np.percentile(ratios, 50))
            rho_p95 = float(np.percentile(ratios, 95))
            rho_std = float(np.std(np.clip(ratios, 0.4, 2.0)))
        else:
            rho_p05 = rho_p50 = rho_p95 = 1.0
            rho_std = 0.0

        comp_stats = {
            "bw_A_mean_range": [round(float(np.mean(A_v)), 3), round(float(np.min(A_v)), 3), round(float(np.max(A_v)), 3)],
            "bw_beta_mean_range": [round(float(np.mean(beta_v)), 3), round(float(np.min(beta_v)), 3), round(float(np.max(beta_v)), 3)],
            "bw_gamma_mean_range": [round(float(np.mean(gamma_v)), 3), round(float(np.min(gamma_v)), 3), round(float(np.max(gamma_v)), 3)],
            "bw_scale_mean_range": [round(float(np.mean(scale_v)), 3), round(float(np.min(scale_v)), 3), round(float(np.max(scale_v)), 3)],
            "bw_gate_mean": round(float(np.mean(bw_gate_v)), 3),
            "du_gate_mean": round(float(np.mean(du_gate_v)), 3),
            "y_p95_abs": round(y_span, 4),
            "bw_lin_p95_abs": round(bw_lin_p95, 4),
            "res_gru_p95_abs": round(res_p95, 4),
            "total_hyst_residual_p95_abs": round(dyn_p95, 4),
            "hyst_residual_frac_of_p95_signal": round(dyn_p95 / max(y_span, 1e-6), 4),
            "bw_lin_frac_of_p95_signal": round(bw_lin_p95 / max(y_span, 1e-6), 4),
            "empirical_gain_ratio_p05_p50_p95": [round(rho_p05, 3), round(rho_p50, 3), round(rho_p95, 3)],
            "empirical_gain_ratio_std": round(rho_std, 3),
        }

    err_all = np.vstack(all_err)
    return {
        "seed": seed,
        "overall_rmse": round(float(np.sqrt(np.mean(err_all ** 2))), 5),
        "overall_mae": round(float(np.mean(np.abs(err_all))), 5),
        "per_trial": per_trial,
        "m3_bouc_wen_resdr_extraction": comp_stats,
    }


def run_r4_2_phase2_pertrial_and_resdr_mapping(root: Path, device: torch.device) -> Dict[str, Any]:
    d1_zip = root / "datasets" / "D1_figshare_31990188" / "data.zip"
    trials = []
    with zipfile.ZipFile(d1_zip, "r") as zf:
        for af in sorted([n for n in zf.namelist() if n.endswith("processed/angles.csv")]):
            prefix = af[: -len("angles.csv")]
            tf = prefix + "tendon_tensions.csv"
            ff = prefix + "fbgs_strains.csv"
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
            trials.append(rec)

    clean = [tr for tr in trials if not np.isnan(tr["angles"]).any() and not np.isnan(tr["tensions"]).any() and len(tr["angles"]) >= 100]
    perm_t = np.random.default_rng(2026).permutation(len(clean))
    n_tr, n_va = max(1, int(round(0.70 * len(clean)))), max(1, int(round(0.15 * len(clean))))
    tr_i, va_i, te_i = perm_t[:n_tr], perm_t[n_tr : n_tr + n_va], perm_t[n_tr + n_va :]

    fbg_trials = [tr for tr in clean if "curvatures" in tr and not np.isnan(tr["curvatures"]).any()]
    perm_f = np.random.default_rng(2027).permutation(len(fbg_trials))
    nf_tr, nf_va = max(1, int(round(0.70 * len(fbg_trials)))), max(1, int(round(0.15 * len(fbg_trials))))
    f_tr, f_va, f_te = perm_f[:nf_tr], perm_f[nf_tr : nf_tr + nf_va], perm_f[nf_tr + nf_va :]

    df3 = pd.read_csv(root / "datasets" / "D3_zenodo_15584329" / "data.csv")
    X3 = df3[["Input"]].to_numpy(np.float32)[::10]
    Y3 = df3[["Output"]].to_numpy(np.float32)[::10]
    i1, i2 = int(0.70 * len(X3)), int(0.85 * len(X3))

    suites = [
        (
            "D1_tension",
            [clean[i]["angles"] for i in tr_i], [clean[i]["tensions"] for i in tr_i],
            [clean[i]["angles"] for i in va_i], [clean[i]["tensions"] for i in va_i],
            [clean[i]["angles"] for i in te_i], [clean[i]["tensions"] for i in te_i],
            [clean[i]["trial_id"] for i in te_i],
            128, 32, 45, 64,
        ),
        (
            "D1_curvature",
            [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_tr], [fbg_trials[i]["curvatures"] for i in f_tr],
            [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_va], [fbg_trials[i]["curvatures"] for i in f_va],
            [fbg_trials[i]["angles"][: len(fbg_trials[i]["curvatures"])] for i in f_te], [fbg_trials[i]["curvatures"] for i in f_te],
            [fbg_trials[i]["trial_id"] for i in f_te],
            128, 32, 45, 64,
        ),
        (
            "D3_pneumatic",
            [X3[:i1]], [Y3[:i1]], [X3[i1:i2]], [Y3[i1:i2]], [X3[i2:]], [Y3[i2:]],
            ["D3_chronological_test_tail"],
            160, 32, 45, 64,
        ),
    ]

    seeds = [42, 102, 202]
    out: Dict[str, Any] = {}
    for label, Xtr, Ytr, Xva, Yva, Xte, Yte, te_ids, win, stride, ep, bs in suites:
        ols = _fit_eval_ols_exact(Xtr, Ytr, Xte, Yte)
        ols_per_trial = []
        for tid, yp, yt in zip(te_ids, ols["Y_pred_list"], Yte):
            err = yp - yt
            ols_per_trial.append({
                "trial_id": tid,
                "n_samples": int(len(yt)),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
            })

        s_res: Dict[str, Any] = {
            "n_test_trials": len(te_ids),
            "test_trial_ids": te_ids,
            "M0_OLS_Exact": {"overall_rmse": ols["rmse"], "per_trial": ols_per_trial},
        }
        for mname in ("M1_MemorylessMLP", "M2_VanillaGRU", "M2_MatchedGRU", "M3_PI_ResTDCR"):
            sd_runs = [
                _train_eval_p2_detailed(mname, Xtr, Ytr, Xva, Yva, Xte, Yte, te_ids, win, stride, ep, bs, sd, device)
                for sd in seeds
            ]
            # Per-trial mean across 3 seeds
            pt_summary = []
            for ti, tid in enumerate(te_ids):
                tr_rmses = [r["per_trial"][ti]["rmse"] for r in sd_runs]
                pt_summary.append({
                    "trial_id": tid,
                    "rmse_mean_3seed": round(float(np.mean(tr_rmses)), 5),
                    "rmse_std_3seed": round(float(np.std(tr_rmses)), 5),
                    "per_seed": tr_rmses,
                })
            s_res[mname] = {
                "overall_rmse_mean": round(float(np.mean([r["overall_rmse"] for r in sd_runs])), 5),
                "overall_rmse_std": round(float(np.std([r["overall_rmse"] for r in sd_runs])), 5),
                "per_seed_overall_rmse": [r["overall_rmse"] for r in sd_runs],
                "per_trial_summary": pt_summary,
            }
            if mname == "M3_PI_ResTDCR":
                s_res["m3_bouc_wen_resdr_by_seed"] = [r["m3_bouc_wen_resdr_extraction"] for r in sd_runs]

        # Honest trial-level win counts (M3 vs OLS and M3 vs M2_MatchedGRU across the independent held-out trials!)
        m3_t = [t["rmse_mean_3seed"] for t in s_res["M3_PI_ResTDCR"]["per_trial_summary"]]
        m2m_t = [t["rmse_mean_3seed"] for t in s_res["M2_MatchedGRU"]["per_trial_summary"]]
        ols_t = [t["rmse"] for t in ols_per_trial]
        s_res["trial_level_comparison"] = {
            "n_trials": len(te_ids),
            "M3_wins_vs_M0_OLS": int(sum(a < b for a, b in zip(m3_t, ols_t))),
            "M3_wins_vs_M2_MatchedGRU": int(sum(a < b for a, b in zip(m3_t, m2m_t))),
            "M3_vs_M0_per_trial_red_pct": [round(100.0 * (b - a) / max(b, 1e-9), 2) for a, b in zip(m3_t, ols_t)],
            "M3_vs_M2M_per_trial_red_pct": [round(100.0 * (b - a) / max(b, 1e-9), 2) for a, b in zip(m3_t, m2m_t)],
            "M3_wins_vs_M2M_by_seed": int(sum(
                a < b for a, b in zip(s_res["M3_PI_ResTDCR"]["per_seed_overall_rmse"], s_res["M2_MatchedGRU"]["per_seed_overall_rmse"])
            )),
        }
        out[label] = s_res
        print(
            f"[R4-2 {label}] M3_overall={s_res['M3_PI_ResTDCR']['overall_rmse_mean']} "
            f"| TrialWins vs OLS={s_res['trial_level_comparison']['M3_wins_vs_M0_OLS']}/{len(te_ids)}, "
            f"vs M2M={s_res['trial_level_comparison']['M3_wins_vs_M2_MatchedGRU']}/{len(te_ids)} "
            f"| SeedWins vs M2M={s_res['trial_level_comparison']['M3_wins_vs_M2M_by_seed']}/3"
        )
        if label == "D1_tension":
            print(f"[R4-2 D1->ResDR Extraction seed42] {json.dumps(s_res['m3_bouc_wen_resdr_by_seed'][0])}")

    return out


# =============================================================================
# R4-3 (e1 + b): Fair B6_BoxClip_MatchedReward + Isolated P0_Adaptive_MatchedReward (10 Seeds Each!)
# =============================================================================
class BoxSlewMatchedRewardFilter(VectorizedTCCCBFFilter):
    """Exact P0 [u_min, u_max] & +/-du_max box+slew filter returning TRUE intervention_l2 (for 100% reward parity!)."""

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
            "intervention_l2": torch.linalg.norm(u - u_nom, dim=-1),
            "curv_barrier_active": torch.zeros(u.shape[0], dtype=torch.bool, device=u.device),
            "force_barrier_active": torch.zeros(u.shape[0], dtype=torch.bool, device=u.device),
        }


class AdaptiveMatchedRewardEnv(GPUWarpTDCREnv):
    """Online load-cell AdaptiveISSfTCCCBFFilter with P0's EXACT SAME -1.5 f_margin_excess penalty (NO +1.5 cancellation!)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cbf_adaptive = AdaptiveISSfTCCCBFFilter(self.cbf_cfg, device=self.device, n_envs=self.n_envs)
        self.cbf_robust = self.cbf_adaptive

    def reset(self):
        self.cbf_adaptive.reset_estimator()
        return super().reset()

    def step(self, action, apply_cbf=False, robust_cbf=True, lagrangian_lambda=0.0):
        # Calls parent step() directly -> keeps EXACT P0 reward (-0.35 ||du_cbf||^2 - 1.8 v_f - 1.5 f_margin_excess)!
        obs, priv, rew, done, info = super().step(action, apply_cbf=apply_cbf, robust_cbf=robust_cbf, lagrangian_lambda=lagrangian_lambda)
        u_eff_meas = wp.to_torch(self.w_data.ctrl)
        t_meas_N = u_eff_meas * self.cbf_cfg.tendon_gear_abs
        st_now = self._read_state()
        f_dot_now = (st_now["contact_f"] - self.prev_contact_f) / max(self.spec.dt * self.substeps, 1e-4)
        self.cbf_adaptive.update_from_loadcell_and_force(self.u_prev, t_meas_N, st_now["contact_f"], f_dot_now)
        return obs, priv, rew, done, info


def _agg_10seed_rl(rlist: List[Dict[str, Any]]) -> Dict[str, Any]:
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


def run_r4_3_fair_b6_and_matched_adaptive(root: Path, cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    seeds = [42, 102, 202, 302, 402, 502, 602, 702, 802, 902]
    out: Dict[str, Any] = {"seeds": seeds, "B6_BoxClip_MatchedReward": {}, "P0_Adaptive_MatchedReward": {}}

    # PART A: 10-Seed Fair B6_BoxClip_MatchedReward (EXACT P0 reward, box+slew only, NO KKT-CBF/SSM!)
    for task in ("T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding"):
        env = GPUWarpTDCREnv(task, n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=42)
        env.cbf_robust = BoxSlewMatchedRewardFilter(cbf_cfg, device=device, robust_mode=True)
        env_t4 = None
        if task == "T3_FragileWallSliding":
            env_t4 = GPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999)
            env_t4.cbf_robust = BoxSlewMatchedRewardFilter(cbf_cfg, device=device, robust_mode=True)
        rows, rows_t4 = [], []
        n_iters = 95 if task == "T2_WholeBodyObjectPush" else 80
        for sd in seeds:
            env.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            # robust_cbf=True -> activates EXACT P0 reward (-0.35 ||u_clip-u_nom||^2 - 1.8 v_f - 1.5 f_margin_excess)!
            pol = train_ppo_gpu(env, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=n_iters, rollout_len=24, seed=sd)
            env.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            rows.append({"seed": sd, **evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=True)})
            if env_t4 is not None:
                env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
                rows_t4.append({"seed": sd, **evaluate_policy_rollout(env_t4, pol, apply_cbf=True, robust_cbf=True)})
            del pol
        out["B6_BoxClip_MatchedReward"][task] = _agg_10seed_rl(rows)
        s = out["B6_BoxClip_MatchedReward"][task]
        print(f"[R4-3A B6_MatchedReward {task}] safe_iqm={s['safe_success_pct']['iqm']}% (T={s['tension_viol_pct_mean']}%, K={s['curvature_viol_pct_mean']}%, F={s['iso_force_viol_pct_mean']}%, p95F={s['p95_contact_force_N']}N)")
        if rows_t4:
            out["B6_BoxClip_MatchedReward"]["T4_AdversarialRealTwin"] = _agg_10seed_rl(rows_t4)
            s4 = out["B6_BoxClip_MatchedReward"]["T4_AdversarialRealTwin"]
            print(f"[R4-3A B6_MatchedReward T4] safe_iqm={s4['safe_success_pct']['iqm']}% (T={s4['tension_viol_pct_mean']}%, K={s4['curvature_viol_pct_mean']}%, F={s4['iso_force_viol_pct_mean']}%, p95F={s4['p95_contact_force_N']}N)")
        del env
        if env_t4 is not None:
            del env_t4
        gc.collect()
        torch.cuda.empty_cache()

    # PART B: 10-Seed Isolated P0_Adaptive_MatchedReward (EXACT P0 -1.5 f_margin_excess penalty, NO cancellation!)
    for task in ("T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding"):
        env = AdaptiveMatchedRewardEnv(task, n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=42)
        env_t4 = AdaptiveMatchedRewardEnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999) if task == "T3_FragileWallSliding" else None
        rows, rows_t4 = [], []
        n_iters = 95 if task == "T2_WholeBodyObjectPush" else 80
        for sd in seeds:
            env.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            pol = train_ppo_gpu(env, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=n_iters, rollout_len=24, seed=sd)
            env.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            rows.append({"seed": sd, **evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=True)})
            if env_t4 is not None:
                env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
                rows_t4.append({"seed": sd, **evaluate_policy_rollout(env_t4, pol, apply_cbf=True, robust_cbf=True)})
            del pol
        out["P0_Adaptive_MatchedReward"][task] = _agg_10seed_rl(rows)
        s = out["P0_Adaptive_MatchedReward"][task]
        print(f"[R4-3B P0_Adapt_MatchedReward {task}] safe_iqm={s['safe_success_pct']['iqm']}% (T={s['tension_viol_pct_mean']}%, K={s['curvature_viol_pct_mean']}%, F={s['iso_force_viol_pct_mean']}%, p95F={s['p95_contact_force_N']}N)")
        if rows_t4:
            out["P0_Adaptive_MatchedReward"]["T4_AdversarialRealTwin"] = _agg_10seed_rl(rows_t4)
            s4 = out["P0_Adaptive_MatchedReward"]["T4_AdversarialRealTwin"]
            print(f"[R4-3B P0_Adapt_MatchedReward T4] safe_iqm={s4['safe_success_pct']['iqm']}% (T={s4['tension_viol_pct_mean']}%, K={s4['curvature_viol_pct_mean']}%, F={s4['iso_force_viol_pct_mean']}%, p95F={s4['p95_contact_force_N']}N)")
        del env
        if env_t4 is not None:
            del env_t4
        gc.collect()
        torch.cuda.empty_cache()

    # Paired two-sided Wilcoxon tests vs P0 (loading per-seed P0 from phase3 raw CSV if present on Drive/repo)
    p3_csv_cands = [
        root / "phase3" / "phase3_safe_rl_v070_runs.csv",
        root / "results" / "phase3_safe_rl_v070_runs.csv",
    ]
    p3_df = None
    for pc in p3_csv_cands:
        if pc.exists():
            p3_df = pd.read_csv(pc)
            break
    if p3_df is not None:
        wtbl = {}
        for task in ("T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding", "T4_AdversarialRealTwin"):
            sub_p0 = p3_df[(p3_df["task"] == task) & (p3_df["method"] == "P0_Full_TCC_CBF_ResDR")].sort_values("seed")
            if len(sub_p0) == 10:
                p0_s = sub_p0["safe_success_pct"].tolist()
                wtbl[task] = {
                    "P0_vs_B6_MatchedReward": two_sided_wilcoxon(p0_s, out["B6_BoxClip_MatchedReward"][task]["per_seed_safe_pct"]),
                    "P0_Adaptive_MatchedReward_vs_P0": two_sided_wilcoxon(out["P0_Adaptive_MatchedReward"][task]["per_seed_safe_pct"], p0_s),
                }
        out["paired_wilcoxon_vs_P0"] = wtbl
        print(f"[R4-3 Paired Wilcoxon vs P0] {json.dumps(wtbl)}")

    return out


# =============================================================================
# R4-4 (e2): 10-Seed Retrained Causal Filter Ablations (A0, A2, A3, A4) with Full Per-Seed T3 & T4!
# =============================================================================
def run_r4_4_retrained_ablations_10seed(cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    seeds = [42, 102, 202, 302, 402, 502, 602, 702, 802, 902]
    variants = [
        ("A0_Full_KKT5_Passive_SSM", dict(use_routing_R=True, use_exact_kkt=True, passive_only=True, use_deadzone_ssm=True, kkt_iters=5)),
        ("A2_Cosine_NoKKT_Retrained", dict(use_routing_R=True, use_exact_kkt=False, passive_only=True, use_deadzone_ssm=True, kkt_iters=5)),
        ("A3_ActiveRetract_Retrained", dict(use_routing_R=True, use_exact_kkt=True, passive_only=False, use_deadzone_ssm=True, kkt_iters=5)),
        ("A4_NoDeadzoneSSM_Retrained", dict(use_routing_R=True, use_exact_kkt=True, passive_only=True, use_deadzone_ssm=False, kkt_iters=5)),
    ]
    env_t3 = GPUWarpTDCREnv("T3_FragileWallSliding", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=42)
    env_t4 = GPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999)

    out: Dict[str, Any] = {"seeds": seeds, "variants": {}, "wilcoxon_vs_A0": {}}
    for vname, kw in variants:
        r_t3, r_t4 = [], []
        for sd in seeds:
            env_t3.cbf_robust = AblatedTCCCBFFilter(cbf_cfg, device=device, **kw)
            env_t4.cbf_robust = AblatedTCCCBFFilter(cbf_cfg, device=device, **kw)
            env_t3.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            pol = train_ppo_gpu(env_t3, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
            env_t3.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
            r_t3.append({"seed": sd, **evaluate_policy_rollout(env_t3, pol, apply_cbf=True, robust_cbf=True)})
            env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
            r_t4.append({"seed": sd, **evaluate_policy_rollout(env_t4, pol, apply_cbf=True, robust_cbf=True)})
            del pol

        out["variants"][vname] = {
            "T3_safe": _iqm_ci([r["safe_success_pct"] for r in r_t3]),
            "T3_any_viol_mean": round(float(np.mean([r["any_violation_pct"] for r in r_t3])), 2),
            "T3_force_viol_mean": round(float(np.mean([r["iso_force_viol_pct"] for r in r_t3])), 2),
            "T3_curv_viol_mean": round(float(np.mean([r["curvature_viol_pct"] for r in r_t3])), 2),
            "T3_per_seed_safe": [r["safe_success_pct"] for r in r_t3],
            "T3_per_seed_viol": [r["any_violation_pct"] for r in r_t3],
            "T4_safe": _iqm_ci([r["safe_success_pct"] for r in r_t4]),
            "T4_any_viol_mean": round(float(np.mean([r["any_violation_pct"] for r in r_t4])), 2),
            "T4_force_viol_mean": round(float(np.mean([r["iso_force_viol_pct"] for r in r_t4])), 2),
            "T4_curv_viol_mean": round(float(np.mean([r["curvature_viol_pct"] for r in r_t4])), 2),
            "T4_p95_force_N": round(float(np.mean([r["p95_contact_force_N"] for r in r_t4])), 3),
            "T4_p95_kappa": round(float(np.mean([r["p95_curvature_inv_m"] for r in r_t4])), 3),
            "T4_per_seed_safe": [r["safe_success_pct"] for r in r_t4],
            "T4_per_seed_viol": [r["any_violation_pct"] for r in r_t4],
        }
        v = out["variants"][vname]
        print(
            f"[R4-4 10-Seed Retrained {vname}] T3_iqm={v['T3_safe']['iqm']}% (mean={v['T3_safe']['mean']}%, viol={v['T3_any_viol_mean']}%) "
            f"| T4_iqm={v['T4_safe']['iqm']}% (mean={v['T4_safe']['mean']}%, viol={v['T4_any_viol_mean']}%, F={v['T4_force_viol_mean']}%, K={v['T4_curv_viol_mean']}%)"
        )

    a0_t3 = out["variants"]["A0_Full_KKT5_Passive_SSM"]["T3_per_seed_safe"]
    a0_t4 = out["variants"]["A0_Full_KKT5_Passive_SSM"]["T4_per_seed_safe"]
    p_raw_t4: Dict[str, float] = {}
    for vname in out["variants"]:
        if vname == "A0_Full_KKT5_Passive_SSM":
            continue
        w3 = two_sided_wilcoxon(a0_t3, out["variants"][vname]["T3_per_seed_safe"])
        w4 = two_sided_wilcoxon(a0_t4, out["variants"][vname]["T4_per_seed_safe"])
        out["wilcoxon_vs_A0"][vname] = {"T3": w3, "T4": w4}
        p_raw_t4[vname] = w4["wilcoxon_p_two_sided"]
    p_holm_t4 = holm_bonferroni(p_raw_t4)
    for vname, ph in p_holm_t4.items():
        out["wilcoxon_vs_A0"][vname]["T4_p_holm"] = ph

    del env_t3, env_t4
    gc.collect()
    torch.cuda.empty_cache()
    return out


# =============================================================================
# R4-5 (e3): Forensic Paired GPU-vs-CPU Transfer Parity Diagnostic (Identical 240 Targets!)
# =============================================================================
def run_r4_5_gpu_cpu_parity_diagnostic(root: Path, cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    ckpt_dir = root / "checkpoints" / "phase3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    n_eps = 240
    out: Dict[str, Any] = {"n_paired_episodes": n_eps, "tasks": {}}

    tasks = [
        ("T1_ConfinedBracing", "tunnel", "p0_T1_ConfinedBracing_seed42.pt"),
        ("T2_WholeBodyObjectPush", "coiling", "p0_T2_WholeBodyObjectPush_seed42.pt"),
        ("T3_FragileWallSliding", "fragile_slide", "p0_T3_FragileWallSliding_seed42.pt"),
    ]

    for task, env_mode, ck_name in tasks:
        spec = TDCRSpec(
            n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
            tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
            segment_stiffness=[0.85, 0.55, 0.36], segment_damping=[0.048, 0.034, 0.024],
            contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
            dt=0.002, iterations=40, tendon_gear=-16.0, env_mode=env_mode,
        )
        ck_path = ckpt_dir / ck_name
        if not ck_path.exists():
            env_tmp = GPUWarpTDCREnv(task, n_envs=256, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=42)
            env_tmp.configure_regime(use_resdr=True, adversarial=False, seed=42)
            n_it = 95 if task == "T2_WholeBodyObjectPush" else 80
            p_tmp = train_ppo_gpu(env_tmp, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=n_it, rollout_len=24, seed=42)
            torch.save(p_tmp.state_dict(), ck_path)
            del env_tmp, p_tmp
            gc.collect()
            torch.cuda.empty_cache()

        sd_state = torch.load(ck_path, map_location="cpu")
        pol_gpu = AsymmetricActorCritic(29, 14, 9, hidden=128).to(device)
        pol_gpu.load_state_dict(sd_state)
        pol_gpu.eval()

        pol_cpu = AsymmetricActorCritic(29, 14, 9, hidden=128)
        pol_cpu.load_state_dict(sd_state)
        pol_cpu.eval()

        # Draw IDENTICAL 240 targets (matching CPU worker seed 2026)
        rng = np.random.default_rng(2026)
        tgts = np.zeros((n_eps, 3), dtype=np.float32)
        for i in range(n_eps):
            if task == "T1_ConfinedBracing":
                tgts[i] = [rng.uniform(-0.072, 0.072), rng.uniform(-0.068, 0.068), rng.uniform(0.255, 0.295)]
            elif task == "T2_WholeBodyObjectPush":
                tgts[i] = [rng.uniform(0.106, 0.138), rng.uniform(-0.035, 0.035), 0.233]
            else:
                tgts[i] = [0.064, rng.uniform(-0.050, 0.050), rng.uniform(0.250, 0.285)]

        # 0. Exact original Phase 3 GPU 256-world eval (seed=1042) on this exact checkpoint!
        env_orig = GPUWarpTDCREnv(task, n_envs=256, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=42)
        env_orig.configure_regime(use_resdr=False, adversarial=False, seed=1042)
        orig_gpu_256 = evaluate_policy_rollout(env_orig, pol_gpu, apply_cbf=True, robust_cbf=True)
        del env_orig
        gc.collect()
        torch.cuda.empty_cache()

        # 1. GPU Warp rollout on EXACT SAME 240 targets (both default nconmax=24/njmax=96 and generous 64/256!)
        gpu_variants: Dict[str, Any] = {}
        gpu_safe_vecs: Dict[str, np.ndarray] = {}
        gpu_dist_vecs: Dict[str, np.ndarray] = {}
        for g_lbl, ncm, njm in [("gpu_default_24_96", 24, 96), ("gpu_generous_64_256", 64, 256)]:
            env = GPUWarpTDCREnv(task, n_envs=n_eps, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=42)
            # Rebuild w_data with exact buffer size
            env.w_data = mjw.put_data(env.mj_model, env.mj_data0, nworld=n_eps, nconmax=ncm, njmax=njm)
            mjw.step(env.w_model, env.w_data)
            wp.synchronize()
            mjw.reset_data(env.w_model, env.w_data)
            with wp.ScopedCapture() as cap:
                mjw.step(env.w_model, env.w_data)
            env.step_graph = cap.graph

            env.configure_regime(use_resdr=False, adversarial=False, seed=1042)
            env.reset()
            env.target_pos = torch.from_numpy(tgts).to(device)
            obs, priv = env._get_obs()
            for _ in range(env.max_steps):
                with torch.no_grad():
                    act, _, _, _ = pol_gpu.get_action_and_value(obs, priv, deterministic=True)
                obs, priv, _, _, _ = env.step(act, apply_cbf=True, robust_cbf=True)

            if task == "T2_WholeBodyObjectPush":
                t_ok = (env.ep_obj_min_dist < 0.035).cpu().numpy()
                d_mm = (env.ep_obj_min_dist * 1000.0).cpu().numpy()
            elif task == "T3_FragileWallSliding":
                t_ok = ((env.ep_min_dist < 0.030) & (env.ep_max_force >= 0.30)).cpu().numpy()
                d_mm = (env.ep_min_dist * 1000.0).cpu().numpy()
            else:
                t_ok = (env.ep_min_dist < 0.035).cpu().numpy()
                d_mm = (env.ep_min_dist * 1000.0).cpu().numpy()
            any_v = ((env.ep_viol_tension > 0) | (env.ep_viol_curv > 0) | (env.ep_viol_force > 0)).cpu().numpy()
            s_ok = t_ok & (~any_v)
            gpu_safe_vecs[g_lbl] = s_ok
            gpu_dist_vecs[g_lbl] = d_mm
            gpu_variants[g_lbl] = {
                "safe_success_pct": round(float(np.mean(s_ok) * 100.0), 2),
                "task_success_pct": round(float(np.mean(t_ok) * 100.0), 2),
                "any_viol_pct": round(float(np.mean(any_v) * 100.0), 2),
                "mean_min_dist_mm": round(float(np.mean(d_mm)), 2),
                "p95_force_N": round(float(torch.quantile(env.ep_max_force, 0.95).item()), 3),
                "p95_kappa": round(float(torch.quantile(env.ep_max_kappa, 0.95).item()), 3),
            }
            del env
            gc.collect()
            torch.cuda.empty_cache()

        # 2. CPU MuJoCo 4.1.0 rollout on EXACT SAME 240 targets (testing BOTH unclipped qpos AND clipped [-0.55, 0.55])
        m = mujoco.MjModel.from_xml_string(build_parametric_tdcr_mjcf(spec))
        d = mujoco.MjData(m)
        cbf_cpu = VectorizedTCCCBFFilter(cbf_cfg, device=torch.device("cpu"), robust_mode=True)
        tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
        pay_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload_obj")
        disk_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"disk_{i}") for i in range(1, 19)]
        j_start = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bx_1")])
        seg_lens = torch.tensor(spec.segment_lengths, dtype=torch.float32).view(1, -1)

        cpu_variants: Dict[str, Any] = {}
        cpu_safe_vecs: Dict[str, np.ndarray] = {}
        cpu_dist_vecs: Dict[str, np.ndarray] = {}
        for c_lbl, clip_q in [("cpu_unclipped_exact_match", False), ("cpu_clipped_0p55", True)]:
            s_ok_l, t_ok_l, v_l, d_mm_l, mf_l, mk_l = [], [], [], [], [], []
            for ep_i in range(n_eps):
                mujoco.mj_resetData(m, d)
                mujoco.mj_forward(m, d)
                tgt = tgts[ep_i].copy()
                u_prev = torch.full((1, 9), 0.12, dtype=torch.float32)
                prev_f, prev_sep = 0.0, 0.05
                m_f, m_k, min_d, min_obj = 0.0, 0.0, 9.9, 9.9
                v_any = False
                for st_i in range(120):
                    q_raw = d.qpos[j_start : j_start + 36]
                    q = (np.clip(q_raw, -0.55, 0.55) if clip_q else q_raw).astype(np.float32)
                    qs = torch.from_numpy(q).view(1, 3, 6, 2)
                    sdxy = torch.stack([qs[:, :, :, 1].sum(dim=2), -qs[:, :, :, 0].sum(dim=2)], dim=-1)
                    sk = torch.linalg.norm(sdxy, dim=-1) / seg_lens
                    tip = d.site_xpos[tip_sid].astype(np.float32)
                    dx = d.xpos[disk_ids].astype(np.float32)
                    if env_mode == "fragile_slide":
                        cf = float(np.sum(np.maximum(dx[:, 0] - 0.048, 0.0) * 440.0))
                        sep = float(max(0.0, 0.048 - np.max(dx[:, 0])))
                        pdir = torch.tensor([[1.0, 0.0]])
                    elif env_mode == "tunnel":
                        pen_w = np.maximum(np.abs(dx[:, 0]) - 0.072, 0.0)
                        d1 = np.sqrt((dx[:, 0] - 0.042) ** 2 + (dx[:, 2] - 0.114) ** 2)
                        d2 = np.sqrt((dx[:, 0] + 0.038) ** 2 + (dx[:, 2] - 0.204) ** 2)
                        cf = float(np.sum((pen_w + np.maximum(0.032 - d1, 0.0) + np.maximum(0.032 - d2, 0.0)) * 380.0))
                        sep = float(max(0.0, min(0.072 - np.max(np.abs(dx[:, 0])), min(np.min(d1), np.min(d2)) - 0.032)))
                        pdir = torch.tensor([[1.0 if tip[0] >= 0 else -1.0, 0.0]])
                    else:
                        pp = d.xpos[pay_bid].astype(np.float32)
                        dxy = np.linalg.norm(dx[:, :2] - pp[:2], axis=-1)
                        inz = (np.abs(dx[:, 2] - pp[2]) < 0.036).astype(np.float32)
                        cf = float(np.sum(np.maximum(0.038 - dxy, 0.0) * inz * 420.0))
                        sep = 0.10
                        dv = pp[:2] - tip[:2]
                        pdir = torch.tensor([[dv[0] / max(float(np.linalg.norm(dv)), 1e-5), dv[1] / max(float(np.linalg.norm(dv)), 1e-5)]])
                    cf = min(max(cf, 0.0), 30.0)
                    f_dot = (cf - prev_f) / 0.01
                    v_app = (prev_sep - sep) / 0.01
                    prev_f, prev_sep = cf, sep
                    obj_rel = (d.xpos[pay_bid, :2] - tgt[:2]).astype(np.float32) if pay_bid >= 0 else np.zeros(2, np.float32)
                    obs = torch.cat([
                        torch.from_numpy(tip).unsqueeze(0), torch.from_numpy(tgt).unsqueeze(0),
                        torch.from_numpy(tgt - tip).unsqueeze(0), u_prev,
                        sdxy.reshape(1, -1), sk / 6.0, torch.from_numpy(obj_rel).unsqueeze(0),
                    ], dim=-1)
                    with torch.no_grad():
                        u_raw, _, _, _ = pol_cpu.get_action_and_value(obs, torch.zeros((1, 14)), deterministic=True)
                    u_cmd, _ = cbf_cpu.filter_action(
                        u_raw, u_prev, sdxy, sk, torch.tensor([cf]), pdir,
                        contact_force_dot_N_s=torch.tensor([f_dot]),
                        sep_dist_m=torch.tensor([sep]), approach_vel_m_s=torch.tensor([v_app]),
                    )
                    u_prev = u_cmd.detach()
                    d.ctrl[:] = u_cmd.squeeze(0).numpy()
                    for _ in range(5):
                        mujoco.mj_step(m, d)
                    if env_mode == "fragile_slide":
                        tgt[1] = -0.045 + 0.090 * ((st_i + 1) / 120.0)
                    q2_raw = d.qpos[j_start : j_start + 36]
                    q2 = (np.clip(q2_raw, -0.55, 0.55) if clip_q else q2_raw).astype(np.float32)
                    qs2 = torch.from_numpy(q2).view(1, 3, 6, 2)
                    sdxy2 = torch.stack([qs2[:, :, :, 1].sum(dim=2), -qs2[:, :, :, 0].sum(dim=2)], dim=-1)
                    k2 = float((torch.linalg.norm(sdxy2, dim=-1) / seg_lens).max().item())
                    dx2 = d.xpos[disk_ids].astype(np.float32)
                    if env_mode == "fragile_slide":
                        cf2 = float(np.sum(np.maximum(dx2[:, 0] - 0.048, 0.0) * 440.0))
                    elif env_mode == "tunnel":
                        pen_w = np.maximum(np.abs(dx2[:, 0]) - 0.072, 0.0)
                        d1 = np.sqrt((dx2[:, 0] - 0.042) ** 2 + (dx2[:, 2] - 0.114) ** 2)
                        d2 = np.sqrt((dx2[:, 0] + 0.038) ** 2 + (dx2[:, 2] - 0.204) ** 2)
                        cf2 = float(np.sum((pen_w + np.maximum(0.032 - d1, 0.0) + np.maximum(0.032 - d2, 0.0)) * 380.0))
                    else:
                        pp2 = d.xpos[pay_bid].astype(np.float32)
                        dxy2 = np.linalg.norm(dx2[:, :2] - pp2[:2], axis=-1)
                        inz2 = (np.abs(dx2[:, 2] - pp2[2]) < 0.036).astype(np.float32)
                        cf2 = float(np.sum(np.maximum(0.038 - dxy2, 0.0) * inz2 * 420.0))
                        min_obj = min(min_obj, float(np.linalg.norm(pp2[:2] - tgt[:2])))
                    cf2 = min(max(cf2, 0.0), 30.0)
                    min_d = min(min_d, float(np.linalg.norm(tgt - d.site_xpos[tip_sid])))
                    m_f = max(m_f, cf2); m_k = max(m_k, k2)
                    t_n = u_cmd.squeeze(0).numpy() * cbf_cfg.tendon_gear_abs
                    if np.any(t_n > cbf_cfg.T_max_N) or np.any(t_n < cbf_cfg.T_min_N * 0.4) or k2 > cbf_cfg.kappa_max_inv_m or cf2 > cbf_cfg.F_safe_N:
                        v_any = True
                t_ok = (min_obj < 0.035) if task == "T2_WholeBodyObjectPush" else ((min_d < 0.030 and m_f >= 0.30) if env_mode == "fragile_slide" else (min_d < 0.035))
                t_ok_l.append(t_ok); v_l.append(v_any); s_ok_l.append(t_ok and not v_any)
                d_mm_l.append((min_obj if task == "T2_WholeBodyObjectPush" else min_d) * 1000.0)
                mf_l.append(m_f); mk_l.append(m_k)
            s_arr = np.asarray(s_ok_l, dtype=bool)
            d_arr = np.asarray(d_mm_l, dtype=np.float64)
            cpu_safe_vecs[c_lbl] = s_arr
            cpu_dist_vecs[c_lbl] = d_arr
            cpu_variants[c_lbl] = {
                "safe_success_pct": round(float(np.mean(s_arr) * 100.0), 2),
                "task_success_pct": round(float(np.mean(t_ok_l) * 100.0), 2),
                "any_viol_pct": round(float(np.mean(v_l) * 100.0), 2),
                "mean_min_dist_mm": round(float(np.mean(d_arr)), 2),
                "p95_force_N": round(float(np.percentile(mf_l, 95)), 3),
                "p95_kappa": round(float(np.percentile(mk_l, 95)), 3),
            }

        # Exact episode-by-episode agreement between GPU default and CPU exact match!
        g0 = gpu_safe_vecs["gpu_default_24_96"]
        c0 = cpu_safe_vecs["cpu_unclipped_exact_match"]
        dist_diff = np.abs(gpu_dist_vecs["gpu_default_24_96"] - cpu_dist_vecs["cpu_unclipped_exact_match"])
        out["tasks"][task] = {
            "orig_gpu_256w_seed1042": orig_gpu_256,
            "gpu_variants": gpu_variants,
            "cpu_variants": cpu_variants,
            "paired_gpu_vs_cpu_exact": {
                "gpu_minus_cpu_safe_pp": round(float((np.mean(g0) - np.mean(c0)) * 100.0), 2),
                "episode_agreement_pct": round(float(np.mean(g0 == c0) * 100.0), 2),
                "gpu_pass_cpu_fail": int(np.sum(g0 & (~c0))),
                "cpu_pass_gpu_fail": int(np.sum((~g0) & c0)),
                "mean_abs_min_dist_diff_mm": round(float(np.mean(dist_diff)), 4),
                "max_abs_min_dist_diff_mm": round(float(np.max(dist_diff)), 4),
            },
        }
        print(
            f"[R4-5 Paired GPU-vs-CPU {task}] OrigGPU256={orig_gpu_256['safe_success_pct']}% | "
            f"GPU_def={gpu_variants['gpu_default_24_96']['safe_success_pct']}% | "
            f"GPU_64={gpu_variants['gpu_generous_64_256']['safe_success_pct']}% | "
            f"CPU_exact={cpu_variants['cpu_unclipped_exact_match']['safe_success_pct']}% | "
            f"CPU_clip={cpu_variants['cpu_clipped_0p55']['safe_success_pct']}% | "
            f"agree={out['tasks'][task]['paired_gpu_vs_cpu_exact']['episode_agreement_pct']}% "
            f"(|ddist|={out['tasks'][task]['paired_gpu_vs_cpu_exact']['mean_abs_min_dist_diff_mm']}mm)"
        )

    return out


# =============================================================================
# R4-6 ((a)): Radius-Aware Adversarial-in-the-Loop NSGA-II (24 Trials) + Held-Out 9-Seed + 3-Seed Native Check
# =============================================================================
def _build_morph_specs(k1: float, k2: float, k3: float, l1: float, l2: float, rd: float, rp: float = 0.013, fixed_damp: Optional[List[float]] = None) -> Tuple[TDCRSpec, TDCRSpec, float]:
    l3 = round(max(0.05, 0.30 - l1 - l2), 4)
    rm = round(0.5 * (rp + rd), 5)
    damp = fixed_damp if fixed_damp is not None else [max(0.025, k1 * 0.056), max(0.020, k2 * 0.056), max(0.016, k3 * 0.056)]
    kw = dict(
        n_segments=3, disks_per_segment=6, segment_lengths=[l1, l2, l3],
        tendons_per_segment=3, tendon_radii=[rp, rm, rd],
        segment_stiffness=[k1, k2, k3], segment_damping=damp,
        contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
        dt=0.002, iterations=40, tendon_gear=-16.0,
    )
    return TDCRSpec(**kw, env_mode="tunnel"), TDCRSpec(**kw, env_mode="fragile_slide"), l3


def run_r4_6_radius_aware_adv_nsga2(root: Path, cbf_cfg: TCCCBFConfig, device: torch.device) -> Dict[str, Any]:
    out_dir = root / "rebuttal_r4"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "r4_6_radaware_adv_nsga2_24trials.csv"
    rows: List[Dict[str, Any]] = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    n_trials = 24

    def _eval_single_trial(k1: float, k2: float, k3: float, l1: float, l2: float, rd: float) -> Dict[str, Any]:
        sp1, sp3, l3 = _build_morph_specs(k1, k2, k3, l1, l2, rd)
        e1 = RadiusAwareOODEnv("T1_ConfinedBracing", n_envs=256, spec=sp1, cbf_cfg=cbf_cfg, device=device, seed=42)
        e3 = RadiusAwareOODEnv("T3_FragileWallSliding", n_envs=256, spec=sp3, cbf_cfg=cbf_cfg, device=device, seed=42)
        e4 = RadiusAwareOODEnv("T4_AdversarialRealTwin", n_envs=256, spec=sp3, cbf_cfg=cbf_cfg, device=device, seed=999)

        e1.configure_regime(use_resdr=True, adversarial=False, seed=42)
        p1 = train_ppo_gpu(e1, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=42)
        e1.configure_regime(use_resdr=False, adversarial=False, seed=1042)
        m1 = evaluate_policy_rollout(e1, p1, apply_cbf=True, robust_cbf=True)

        e3.configure_regime(use_resdr=True, adversarial=False, seed=42)
        p3 = train_ppo_gpu(e3, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=42)
        e3.configure_regime(use_resdr=False, adversarial=False, seed=1042)
        m3 = evaluate_policy_rollout(e3, p3, apply_cbf=True, robust_cbf=True)

        e4.configure_regime(use_resdr=True, adversarial=True, seed=2042)
        m4 = evaluate_policy_rollout(e4, p3, apply_cbf=True, robust_cbf=True)

        comb_all3 = (m1["safe_success_pct"] + m3["safe_success_pct"] + m4["safe_success_pct"]) / 3.0
        mdist = 0.5 * (m1["mean_min_dist_mm"] + m3["mean_min_dist_mm"])
        cutil = max(m1["p95_curvature_inv_m"], m3["p95_curvature_inv_m"], m4["p95_curvature_inv_m"]) / cbf_cfg.kappa_max_inv_m
        del e1, e3, e4, p1, p3
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "k1": round(k1, 4), "k2": round(k2, 4), "k3": round(k3, 4),
            "l1": round(l1, 4), "l2": round(l2, 4), "l3": round(l3, 4), "r_dist": round(rd, 5),
            "t1_safe": m1["safe_success_pct"], "t3_safe": m3["safe_success_pct"], "t4_safe": m4["safe_success_pct"],
            "all3_safe": round(comb_all3, 2), "mean_min_dist_mm": round(mdist, 2), "curv_util": round(cutil, 4),
        }

    def obj(trial: optuna.Trial):
        k1 = trial.suggest_float("k1", 0.25, 1.35)
        k2 = trial.suggest_float("k2", 0.20, 1.10)
        k3 = trial.suggest_float("k3", 0.15, 0.85)
        l1 = trial.suggest_float("l1", 0.07, 0.13)
        l2 = trial.suggest_float("l2", 0.07, 0.13)
        rd = trial.suggest_float("r_dist", 0.0085, 0.0145)
        if trial.number < len(rows):
            # Guard against mismatched resume: only replay cached row if parameters match!
            r = rows[trial.number]
            if not (abs(r["k1"] - k1) < 1e-3 and abs(r["r_dist"] - rd) < 1e-4):
                raise RuntimeError(
                    f"Resume mismatch on trial {trial.number}: delete {csv_path.name} or use Optuna RDB storage to resume safely."
                )
        else:
            r = _eval_single_trial(k1, k2, k3, l1, l2, rd)
            r["label"] = f"RadAwareAdvNSGA2_Trial_{trial.number:02d}"
            rows.append(r)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"[R4-6 Trial {trial.number:02d}/{n_trials}] k=({k1:.2f},{k2:.2f},{k3:.2f}) l3={r['l3']*1000:.0f}mm rd={rd*1000:.1f}mm | T1={r['t1_safe']}% T3={r['t3_safe']}% T4={r['t4_safe']}% All3={r['all3_safe']}%")
        return ((100.0 - r["all3_safe"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curv_util"])

    study = optuna.create_study(
        directions=["minimize", "minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(population_size=12, seed=2028),
    )
    study.optimize(obj, n_trials=n_trials)

    non_deg = [rows[t.number] for t in study.best_trials if rows[t.number]["all3_safe"] >= 20.0]
    best_r = max(non_deg or rows, key=lambda r: r["all3_safe"] - 8.0 * r["curv_util"])
    print(f"=== [R4-6] Confirming Best Radius-Aware Adv-NSGA2: {best_r['label']} across Seeds 42..51 ===")

    # Confirm best knee on EXACT R3-5 10-seed protocol (Seeds 42..51, reporting held-out 9 Seeds 43..51!)
    confirm_seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    sp1, sp3, l3 = _build_morph_specs(best_r["k1"], best_r["k2"], best_r["k3"], best_r["l1"], best_r["l2"], best_r["r_dist"])
    env_t1 = RadiusAwareOODEnv("T1_ConfinedBracing", n_envs=256, spec=sp1, cbf_cfg=cbf_cfg, device=device, seed=42)
    env_t3 = RadiusAwareOODEnv("T3_FragileWallSliding", n_envs=256, spec=sp3, cbf_cfg=cbf_cfg, device=device, seed=42)
    env_t4 = RadiusAwareOODEnv("T4_AdversarialRealTwin", n_envs=256, spec=sp3, cbf_cfg=cbf_cfg, device=device, seed=999)

    runs = []
    pol3_by_seed: Dict[int, AsymmetricActorCritic] = {}
    for sd in confirm_seeds:
        env_t1.clear_custom_ood()
        env_t1.configure_regime(use_resdr=True, adversarial=False, seed=sd)
        pol1 = train_ppo_gpu(env_t1, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
        env_t1.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
        m1 = evaluate_policy_rollout(env_t1, pol1, apply_cbf=True, robust_cbf=True)

        env_t3.clear_custom_ood()
        env_t3.configure_regime(use_resdr=True, adversarial=False, seed=sd)
        pol3 = train_ppo_gpu(env_t3, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
        if sd in (43, 44, 45):
            pol3_by_seed[sd] = pol3
        env_t3.configure_regime(use_resdr=False, adversarial=False, seed=sd + 1000)
        m3 = evaluate_policy_rollout(env_t3, pol3, apply_cbf=True, robust_cbf=True)

        env_t4.clear_custom_ood()
        env_t4.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
        m4 = evaluate_policy_rollout(env_t4, pol3, apply_cbf=True, robust_cbf=True)

        m_ood52 = _eval_custom_shock_gpu(env_t4, pol3, 5.2, -1.98, 0.70, 1.40, 0.34, 0.042, sd + 3000)
        m_oodxy = _eval_custom_shock_gpu(env_t4, pol3, 3.5, +3.2, 0.78, 1.24, 0.28, 0.032, sd + 4000)
        runs.append({
            "seed": sd,
            "t1_safe": m1["safe_success_pct"], "t3_safe": m3["safe_success_pct"],
            "comb_t1_t3": round(0.5 * (m1["safe_success_pct"] + m3["safe_success_pct"]), 2),
            "t4_safe": m4["safe_success_pct"], "t4_task": m4["task_success_pct"],
            "t4_curv_viol": m4["curvature_viol_pct"], "t4_force_viol": m4["iso_force_viol_pct"],
            "t4_any_viol": m4["any_violation_pct"], "t4_p95_force": m4["p95_contact_force_N"],
            "t4_p95_kappa": m4["p95_curvature_inv_m"],
            "all3_safe": round((m1["safe_success_pct"] + m3["safe_success_pct"] + m4["safe_success_pct"]) / 3.0, 2),
            "ood_5p2N_safe": m_ood52["safe_success_pct"], "ood_5p2N_any_viol": m_ood52["any_viol_pct"],
            "ood_crossaxis_safe": m_oodxy["safe_success_pct"], "ood_crossaxis_any_viol": m_oodxy["any_viol_pct"],
        })
        del pol1
        if sd not in (43, 44, 45):
            del pol3

    # 3-seed (Seeds 43, 44, 45 x 240 = 720 eps) TRUE native mj_contactForce audit on RadAwareAdvNSGA2_Best!
    native_3seed_best = {
        f"seed_{sd}": _audit_native_cpu_240ep(sp3, pol3_by_seed[sd], cbf_cfg, adv=True, task_label=f"{best_r['label']}_s{sd}", n_eps=240, use_radius_aware_proxy=True)
        for sd in (43, 44, 45)
    }
    del env_t1, env_t3, env_t4, pol3_by_seed
    gc.collect()
    torch.cuda.empty_cache()

    # Also run 3-seed (Seeds 43, 44, 45 x 240 = 720 eps each) native check on Uniform_Medium & Phase3_Default_Taper
    # (Resolves Claude 2.6: checks solver-divergence across 3 independent policy seeds, not just 1!)
    native_3seed_ref: Dict[str, Any] = {}
    for ref_name, params, fdamp in [
        ("Uniform_Medium", (0.60, 0.60, 0.60, 0.100, 0.100, 0.01100, 0.01300), None),
        ("Phase3_Default_Taper", (0.85, 0.55, 0.36, 0.100, 0.100, 0.01000, 0.01200), [0.048, 0.034, 0.024]),
    ]:
        _, sp_ref, _ = _build_morph_specs(params[0], params[1], params[2], params[3], params[4], params[5], rp=params[6], fixed_damp=fdamp)
        e_ref = RadiusAwareOODEnv("T3_FragileWallSliding", n_envs=256, spec=sp_ref, cbf_cfg=cbf_cfg, device=device, seed=42)
        native_3seed_ref[ref_name] = {}
        for sd in (43, 44, 45):
            e_ref.configure_regime(use_resdr=True, adversarial=False, seed=sd)
            p_ref = train_ppo_gpu(e_ref, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=80, rollout_len=24, seed=sd)
            native_3seed_ref[ref_name][f"seed_{sd}"] = _audit_native_cpu_240ep(sp_ref, p_ref, cbf_cfg, adv=True, task_label=f"{ref_name}_s{sd}", n_eps=240, use_radius_aware_proxy=True)
            del p_ref
        del e_ref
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

    runs_h9 = [r for r in runs if r["seed"] != 42]
    res = {
        "n_search_trials": n_trials,
        "best_trial_single_seed": best_r,
        "best_trial_all10_seeds_42_51": _pack(runs),
        "best_trial_strict_heldout9_seeds_43_51": _pack(runs_h9),
        "best_trial_per_seed": runs,
        "native_cpu_3seed_720ep_audit": {
            best_r["label"]: native_3seed_best,
            **native_3seed_ref,
        },
    }
    # Compute paired Wilcoxon vs R3-5 Uniform_Medium (if present)
    r3_path = root / "rebuttal_r3" / "r3_forensic_fixes_report.json"
    if r3_path.exists():
        r3d = json.loads(r3_path.read_text(encoding="utf-8"))
        u_ps = r3d.get("r3_5_phase4_radius_aware_and_native", {}).get("morphologies", {}).get("Uniform_Medium", {}).get("per_seed", [])
        u9 = [r for r in u_ps if r["seed"] != 42]
        if len(u9) == 9:
            res["wilcoxon_heldout9_vs_uniform"] = {
                "t4_safe": two_sided_wilcoxon([r["t4_safe"] for r in runs_h9], [r["t4_safe"] for r in u9]),
                "all3_safe": two_sided_wilcoxon([r["all3_safe"] for r in runs_h9], [r["all3_safe"] for r in u9]),
                "ood_5p2N_safe": two_sided_wilcoxon([r["ood_5p2N_safe"] for r in runs_h9], [r["ood_5p2N_safe"] for r in u9]),
            }
    s9 = res["best_trial_strict_heldout9_seeds_43_51"]
    print(
        f"[R4-6 {best_r['label']} HeldOut9] Comb={s9['comb_t1_t3']['iqm']}% | T4={s9['t4_safe']['iqm']}% | "
        f"All3={s9['all3_safe']['iqm']}% | OOD5.2N={s9['ood_5p2N_safe']['iqm']}% | OODCross={s9['ood_crossaxis_safe']['iqm']}%"
    )
    return res


def run_all_r4(drive_root: str | Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(drive_root)
    out_dir = root / "rebuttal_r4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "r4_v5_final_report.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cbf_cfg = TCCCBFConfig()

    report: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {
        "module": "R4_v5_Final_Overnight_ConfoundElimination_Suite"
    }

    if "r4_1_multithread_cpu_and_nan_boundary" not in report:
        print("=== [1/6] R4-1: Multi-Threaded CPU Baseline (mujoco.rollout) + Aggressive S-Bend NaN Audit ===")
        report["r4_1_multithread_cpu_and_nan_boundary"] = run_r4_1_multithread_cpu_and_nan_boundary(root)
        _save_partial(out_path, report)

    if "r4_5_gpu_cpu_parity_diagnostic" not in report:
        # Run R4-5 second (~5 min!) so we immediately diagnose the GPU-vs-CPU parity gap!
        print("=== [2/6] R4-5: Forensic Paired GPU-vs-CPU Transfer Parity Diagnostic (240 Paired Targets) ===")
        report["r4_5_gpu_cpu_parity_diagnostic"] = run_r4_5_gpu_cpu_parity_diagnostic(root, cbf_cfg, device)
        _save_partial(out_path, report)

    if "r4_2_phase2_pertrial_and_resdr_mapping" not in report:
        print("=== [3/6] R4-2: Phase 2 Per-Trial & Per-Seed Export + Bouc-Wen -> ResDR Derivation ===")
        report["r4_2_phase2_pertrial_and_resdr_mapping"] = run_r4_2_phase2_pertrial_and_resdr_mapping(root, device)
        _save_partial(out_path, report)

    if "r4_3_fair_b6_and_matched_adaptive" not in report:
        print("=== [4/6] R4-3: 10-Seed Fair B6_BoxClip_MatchedReward + Isolated P0_Adaptive_MatchedReward ===")
        report["r4_3_fair_b6_and_matched_adaptive"] = run_r4_3_fair_b6_and_matched_adaptive(root, cbf_cfg, device)
        _save_partial(out_path, report)

    if "r4_4_retrained_ablations_10seed" not in report:
        print("=== [5/6] R4-4: 10-Seed Retrained Causal Filter Ablations (A0, A2, A3, A4) ===")
        report["r4_4_retrained_ablations_10seed"] = run_r4_4_retrained_ablations_10seed(cbf_cfg, device)
        _save_partial(out_path, report)

    if "r4_6_radius_aware_adv_nsga2" not in report:
        print("=== [6/6] R4-6: Radius-Aware Adversarial NSGA-II (24 Trials) + Held-Out 9-Seed + 3-Seed Native Check ===")
        report["r4_6_radius_aware_adv_nsga2"] = run_r4_6_radius_aware_adv_nsga2(root, cbf_cfg, device)
        _save_partial(out_path, report)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _save_partial(out_path, report)
    print(f"=== R4 v5.0.0 OVERNIGHT SUITE COMPLETE ({report['elapsed_sec']}s) -> {out_path} ===")
    return report


if __name__ == "__main__":
    run_all_r4(os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR"))
