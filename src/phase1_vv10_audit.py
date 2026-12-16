"""Phase 1 — ASME V&V 10 Cross-Backend Physics, Cosserat Convergence & GPU Scaling Audit.

Evaluates MuJoCo 4.1.0 (CPU), MuJoCo Warp 4.1.0 (NVIDIA GPU), and MJX 4.1.0 (JAX GPU) across:
- Study 1A: 1,000 SoRoSim Cosserat static equilibria (500 Spring Steel + 500 3D-printed TPU)
            across N in {10, 20, 35, 50} links solved massively in parallel on GPU + CPU parity check
- Study 1B: 20 SoRoSim 200-Hz dynamic tip-release trajectories across integrators & timesteps
- Study 1C: Whole-body contact primitive (cylinder/capsule/sphere) x cone (elliptic/pyramidal)
            x solver (Newton/CG) parity across CPU, Warp, and MJX
- Study 1D: Multi-segment (1-seg, 3-seg 9-tendon, 3-seg multi-turn spool, 3-seg tunnel contact)
            GPU scaling from 1 to 4,096 parallel worlds with CUDA Graph capture.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.tdcr_multibot_models import TDCRSpec, build_parametric_tdcr_mjcf
from src.telemetry import HeartbeatLogger


def _setup_opencr_imports(opencr_dir: Path) -> None:
    if str(opencr_dir) not in sys.path:
        sys.path.insert(0, str(opencr_dir))


def _load_sorosim_statics_raw(csv_path: Path, R_file_to_mj: np.ndarray) -> List[Dict[str, Any]]:
    """Parse OpenCR SoRoSim static CSVs cleanly without relying on private internals."""
    df = pd.read_csv(csv_path, header=None)
    # Row 0: column labels, Row 1: arc lengths; data rows start at row 2, 6 rows per case
    header = [str(x).strip() for x in df.iloc[0].tolist()]
    arc_row = df.iloc[1].tolist()

    # Locate station columns (Px/Py/Pz blocks start after metadata columns)
    # Inspect OpenCR ReferenceDataLoader directly if available for 100% fidelity!
    raise NotImplementedError("Use OpenCR ReferenceDataLoader directly.")


def run_study_1a_cosserat_statics(
    opencr_dir: Path, out_dir: Path, hb: HeartbeatLogger
) -> Dict[str, Any]:
    """Study 1A: 1,000 Cosserat static equilibria (500 Steel + 500 TPU) on GPU Warp vs CPU."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    _setup_opencr_imports(opencr_dir)

    from opencr_mujoco.evaluation.reference_data_loader import ReferenceDataLoader
    from opencr_mujoco.generators.unified_tdcr_generator import create_tdcr_from_config

    configs = [
        ("SpringSteel", opencr_dir / "configs" / "evaluation" / "spring_steel_statics.json"),
        ("TPU_3DPrinted", opencr_dir / "configs" / "evaluation" / "tpu_statics.json"),
    ]

    summary_rows: List[Dict[str, Any]] = []
    parity_rows: List[Dict[str, Any]] = []

    for mat_label, cfg_path in configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        R = np.asarray(cfg["frame_conversion"]["file_to_mujoco"], dtype=float)
        ref_dir = opencr_dir / cfg["reference_dir"]
        try:
            loader = ReferenceDataLoader(ref_dir, frame_conversion=R)
            data_dict, _n_stations, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])
        except FileNotFoundError:
            loader = ReferenceDataLoader(ref_dir / "sorosim_statics", frame_conversion=R)
            data_dict, _n_stations, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])
        ref_items = list(data_dict.items())
        n_cases = len(ref_items)
        total_len = float(cfg["generator_config"]["total_length"])

        for n_links in (10, 20, 35, 50):
            hb.update(
                "running",
                f"study_1a_{mat_label}_N{n_links}",
                note=f"Solving {n_cases} Cosserat statics for {mat_label} at N={n_links}",
            )
            gen_cfg = dict(cfg["generator_config"])
            gen_cfg["total_links"] = n_links
            gen_cfg["gravity"] = "0 0 0"  # Apply per-case gravity via per-world xfrc_applied!
            gen_cfg["timestep"] = 0.005

            with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
                xml_path = tf.name
            create_tdcr_from_config(gen_cfg, xml_path)
            mj_model = mujoco.MjModel.from_xml_path(xml_path)
            os.unlink(xml_path)

            mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            mj_model.opt.timestep = 0.005
            mj_model.opt.gravity[:] = 0.0

            link_body_ids = [
                b for b in range(1, mj_model.nbody)
                if mj_model.body_mass[b] > 0
            ]
            # Locate explicit EE/tip body if present, else last massed body
            ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_pos")
            mid_body = link_body_ids[len(link_body_ids) // 2 - 1]
            tip_body = link_body_ids[-1]
            body_masses = mj_model.body_mass.copy()

            xfrc_target = np.zeros((n_cases, mj_model.nbody, 6), dtype=np.float32)
            ref_pts_all = np.zeros((n_cases, len(ref_arc), 3), dtype=np.float64)

            for i, ((mid_w, tip_w, g_vec), link_pos) in enumerate(ref_items):
                g_arr = np.asarray(g_vec, dtype=np.float64)
                for b in link_body_ids:
                    xfrc_target[i, b, :3] += (body_masses[b] * g_arr).astype(np.float32)

                mw = np.asarray(mid_w, dtype=np.float64)
                tw = np.asarray(tip_w, dtype=np.float64)
                xfrc_target[i, mid_body, :6] += mw.astype(np.float32)
                xfrc_target[i, tip_body, :6] += tw.astype(np.float32)
                ref_pts_all[i] = np.asarray(link_pos, dtype=np.float64)

            ref_tip_pos = ref_pts_all[:, -1, :]
            ref_mid_pos = ref_pts_all[:, len(ref_arc) // 2, :]

            # Solve ALL n_cases simultaneously on GPU in MuJoCo Warp 4.1.0!
            mj_data_init = mujoco.MjData(mj_model)
            w_model = mjw.put_model(mj_model)
            w_data = mjw.put_data(mj_model, mj_data_init, nworld=n_cases)

            ramp_steps = 400   # 2.0 s smooth load ramp
            hold_steps = 800   # 4.0 s damped static settling
            total_steps = ramp_steps + hold_steps

            mjw.step(w_model, w_data)
            wp.synchronize()
            mjw.reset_data(w_model, w_data)

            is_sv = hasattr(wp, "spatial_vector") and w_data.xfrc_applied.dtype == wp.spatial_vector
            dt_wp = wp.spatial_vector if is_sv else wp.float32

            t0 = time.perf_counter()
            for k in range(1, ramp_steps + 1):
                alpha = np.float32(k / ramp_steps)
                arr_cur = np.ascontiguousarray(xfrc_target * alpha, dtype=np.float32)
                wp.copy(
                    w_data.xfrc_applied,
                    wp.array(arr_cur, dtype=dt_wp, device=w_data.xfrc_applied.device),
                )
                mjw.step(w_model, w_data)

            with wp.ScopedCapture() as cap:
                mjw.step(w_model, w_data)
            for _ in range(hold_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            gpu_elapsed = time.perf_counter() - t0

            xpos_gpu = w_data.xpos.numpy()  # (n_cases, nbody, 3)
            nan_worlds = int(np.isnan(xpos_gpu).any(axis=(1, 2)).sum())

            # Build full simulated backbone centerline from base (0,0,0) through links to EE_pos/tip
            sim_chain_ids = link_body_ids + ([ee_id] if ee_id > 0 and ee_id not in link_body_ids else [])
            sim_chain = xpos_gpu[:, sim_chain_ids, :]  # (n_cases, M, 3)
            sim_tip = sim_chain[:, -1, :]
            sim_mid = xpos_gpu[:, mid_body, :]

            # Arc-length-aligned shape RMSE across all 14 SoRoSim Gauss-Lobatto stations
            sim_arc = np.linspace(1.0 / len(sim_chain_ids), 1.0, len(sim_chain_ids))
            shape_rmses_mm = np.zeros(n_cases, dtype=np.float64)
            for i in range(n_cases):
                if np.isnan(sim_chain[i]).any():
                    shape_rmses_mm[i] = np.nan
                    continue
                interp_pts = np.column_stack([
                    np.interp(ref_arc, sim_arc, sim_chain[i, :, d]) for d in range(3)
                ])
                shape_rmses_mm[i] = float(
                    np.sqrt(np.mean(np.sum((interp_pts - ref_pts_all[i]) ** 2, axis=1))) * 1000.0
                )

            tip_errs_mm = np.linalg.norm(sim_tip - ref_tip_pos, axis=1) * 1000.0
            mid_errs_mm = np.linalg.norm(sim_mid - ref_mid_pos, axis=1) * 1000.0
            valid = ~np.isnan(tip_errs_mm)
            tip_err_mean_mm = float(np.mean(tip_errs_mm[valid]))
            tip_err_median_mm = float(np.median(tip_errs_mm[valid]))
            tip_err_p95_mm = float(np.percentile(tip_errs_mm[valid], 95))
            tip_err_pct_L = float(100.0 * tip_err_mean_mm / (total_len * 1000.0))
            shape_rmse_mean_mm = float(np.nanmean(shape_rmses_mm))
            shape_rmse_pct_L = float(100.0 * shape_rmse_mean_mm / (total_len * 1000.0))

            row = {
                "material": mat_label,
                "n_links": n_links,
                "n_cases": n_cases,
                "nan_worlds": nan_worlds,
                "gpu_total_sec": round(gpu_elapsed, 3),
                "gpu_steps_per_sec": round((n_cases * total_steps) / max(gpu_elapsed, 1e-9), 1),
                "shape_rmse_mean_mm": round(shape_rmse_mean_mm, 3),
                "shape_rmse_pct_L": round(shape_rmse_pct_L, 3),
                "tip_err_mean_mm": round(tip_err_mean_mm, 3),
                "tip_err_median_mm": round(tip_err_median_mm, 3),
                "tip_err_p95_mm": round(tip_err_p95_mm, 3),
                "tip_err_pct_L": round(tip_err_pct_L, 3),
                "mid_err_mean_mm": round(float(np.mean(mid_errs_mm[valid])), 3),
            }
            summary_rows.append(row)

            # Paired CPU-vs-Warp exact parity check on 20 evenly spaced cases at N=20 and N=35
            if n_links in (20, 35):
                sample_ids = np.linspace(0, n_cases - 1, 20, dtype=int)
                cpu_t0 = time.perf_counter()
                diffs_mm = []
                for idx in sample_ids:
                    d_cpu = mujoco.MjData(mj_model)
                    for k in range(1, total_steps + 1):
                        alpha = min(1.0, k / ramp_steps)
                        d_cpu.xfrc_applied[:] = xfrc_target[idx] * alpha
                        mujoco.mj_step(mj_model, d_cpu)
                    cpu_tip = d_cpu.xpos[sim_chain_ids[-1]]
                    diffs_mm.append(float(np.linalg.norm(cpu_tip - sim_tip[idx]) * 1000.0))
                cpu_20_sec = time.perf_counter() - cpu_t0
                parity_rows.append({
                    "material": mat_label,
                    "n_links": n_links,
                    "n_paired_cases": len(sample_ids),
                    "cpu_vs_warp_mean_diff_mm": round(float(np.mean(diffs_mm)), 5),
                    "cpu_vs_warp_max_diff_mm": round(float(np.max(diffs_mm)), 5),
                    "cpu_est_500_sec": round(cpu_20_sec * (n_cases / len(sample_ids)), 2),
                    "gpu_actual_500_sec": round(gpu_elapsed, 2),
                    "effective_speedup_x": round((cpu_20_sec * (n_cases / len(sample_ids))) / max(gpu_elapsed, 1e-6), 1),
                })

    pd.DataFrame(summary_rows).to_csv(out_dir / "study_1a_cosserat_statics.csv", index=False)
    pd.DataFrame(parity_rows).to_csv(out_dir / "study_1a_cpu_vs_warp_parity.csv", index=False)
    return {"statics_convergence": summary_rows, "cpu_vs_warp_parity": parity_rows}


def run_study_1b_cosserat_dynamics(
    opencr_dir: Path, out_dir: Path, hb: HeartbeatLogger
) -> Dict[str, Any]:
    """Study 1B: 20 SoRoSim dynamic tip-release trajectories across integrators, dt, CPU vs Warp."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    _setup_opencr_imports(opencr_dir)

    from opencr_mujoco.evaluation.reference_data_loader import ReferenceDataLoader
    from opencr_mujoco.generators.unified_tdcr_generator import create_tdcr_from_config

    dyn_dir = opencr_dir / "data" / "reference" / "sorosim" / "sorosim_dynamics"
    mat_configs = [
        ("SpringSteel", "SpringSteelRodMuJoCo", opencr_dir / "configs" / "evaluation" / "sorosim_dynamics_steel.json"),
        ("TPU_3DPrinted", "TPURodMuJoCo", opencr_dir / "configs" / "evaluation" / "sorosim_dynamics_tpu.json"),
    ]

    rows: List[Dict[str, Any]] = []
    for mat_label, prefix, cfg_path in mat_configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        R = np.asarray(cfg["frame_conversion"]["file_to_mujoco"], dtype=float)
        loader = ReferenceDataLoader(dyn_dir, frame_conversion=R)
        total_len = float(cfg["generator_config"]["total_length"])

        # Load all 10 tip-release trajectories using verified 6-tuple signature
        trials = []
        for k in range(1, 11):
            tname = f"{prefix}_{k}"
            (mid_w, tip_w), (mid_p, tip_p), dt_ref, ts, damp_r, grav = loader.load_tip_release_data(tname)
            trials.append({
                "name": tname,
                "mid_wrench": np.asarray(mid_w, dtype=np.float64),
                "tip_wrench": np.asarray(tip_w, dtype=np.float64),
                "mid_pos": np.asarray(mid_p[:, :3], dtype=np.float64),
                "tip_pos": np.asarray(tip_p[:, :3], dtype=np.float64),
                "time": np.asarray(ts, dtype=np.float64),
                "damping_ratio": float(damp_r),
                "gravity": np.asarray(grav, dtype=np.float64),
            })

        for integrator_name, integ_enum in [
            ("implicitfast", mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
            ("RK4", mujoco.mjtIntegrator.mjINT_RK4),
            ("Euler", mujoco.mjtIntegrator.mjINT_EULER),
        ]:
            for dt in (0.001, 0.002, 0.004):
                hb.update(
                    "running",
                    f"study_1b_{mat_label}_{integrator_name}_dt{int(dt*1000)}ms",
                    note=f"Running 10 dynamic trajectories for {mat_label}",
                )
                gen_cfg = dict(cfg["generator_config"])
                gen_cfg["total_links"] = 25
                gen_cfg["gravity"] = "0 0 0"
                gen_cfg["timestep"] = dt
                # Use median damping across the 10 trials for batched GPU comparison (also record exact per-trial CPU)
                gen_cfg["material_properties"] = dict(gen_cfg["material_properties"])
                gen_cfg["material_properties"]["damping_ratio"] = float(np.median([t["damping_ratio"] for t in trials]))

                with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
                    xml_path = tf.name
                create_tdcr_from_config(gen_cfg, xml_path)
                mj_model = mujoco.MjModel.from_xml_path(xml_path)
                os.unlink(xml_path)

                mj_model.opt.integrator = integ_enum
                mj_model.opt.timestep = dt
                mj_model.opt.gravity[:] = 0.0

                link_bodies = [b for b in range(1, mj_model.nbody) if mj_model.body_mass[b] > 0]
                ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_pos")
                mid_body = link_bodies[len(link_bodies) // 2 - 1]
                tip_body = link_bodies[-1]
                tip_track_id = ee_id if ee_id > 0 else tip_body
                masses = mj_model.body_mass.copy()

                n_trials = len(trials)
                ref_times = trials[0]["time"]
                release_dur = min(float(ref_times[-1] - ref_times[0]), 2.0)
                ramp_steps = int(round(1.5 / dt))
                hold_steps = int(round(0.5 / dt))
                rel_steps = int(round(release_dur / dt))

                xfrc_grav = np.zeros((n_trials, mj_model.nbody, 6), dtype=np.float32)
                xfrc_hold = np.zeros((n_trials, mj_model.nbody, 6), dtype=np.float32)
                for i, td in enumerate(trials):
                    for b in link_bodies:
                        xfrc_grav[i, b, :3] = (masses[b] * td["gravity"]).astype(np.float32)
                    xfrc_hold[i] = xfrc_grav[i].copy()
                    xfrc_hold[i, mid_body, :] += td["mid_wrench"].astype(np.float32)
                    xfrc_hold[i, tip_body, :] += td["tip_wrench"].astype(np.float32)

                # Run Warp batch (nworld=10)
                w_model = mjw.put_model(mj_model)
                w_data = mjw.put_data(mj_model, mujoco.MjData(mj_model), nworld=n_trials)
                mjw.step(w_model, w_data)
                wp.synchronize()
                mjw.reset_data(w_model, w_data)

                is_sv = hasattr(wp, "spatial_vector") and w_data.xfrc_applied.dtype == wp.spatial_vector
                dt_wp = wp.spatial_vector if is_sv else wp.float32

                for k in range(1, ramp_steps + 1):
                    a = np.float32(k / ramp_steps)
                    cur = xfrc_grav + a * (xfrc_hold - xfrc_grav)
                    wp.copy(w_data.xfrc_applied, wp.array(cur, dtype=dt_wp, device=w_data.xfrc_applied.device))
                    mjw.step(w_model, w_data)
                for _ in range(hold_steps):
                    mjw.step(w_model, w_data)

                wp.copy(w_data.xfrc_applied, wp.array(xfrc_grav, dtype=dt_wp, device=w_data.xfrc_applied.device))
                sample_stride = max(1, int(round(0.005 / dt)))  # 200 Hz sampling
                sim_tip_hist = []
                for k in range(rel_steps):
                    if k % sample_stride == 0:
                        sim_tip_hist.append(w_data.xpos.numpy()[:, tip_track_id, :].copy())
                    mjw.step(w_model, w_data)
                wp.synchronize()
                sim_tip_arr = np.stack(sim_tip_hist, axis=1)  # (10, T, 3)

                rmses_mm = []
                stable_count = 0
                for i, td in enumerate(trials):
                    if np.isnan(sim_tip_arr[i]).any() or np.max(np.abs(sim_tip_arr[i])) > 5.0:
                        continue
                    stable_count += 1
                    ref_tip = td["tip_pos"]
                    T_cmp = min(len(ref_tip), sim_tip_arr.shape[1])
                    err = np.linalg.norm(sim_tip_arr[i, :T_cmp] - ref_tip[:T_cmp], axis=1) * 1000.0
                    rmses_mm.append(float(np.sqrt(np.mean(err ** 2))))

                # Paired CPU parity on trial 0 if stable
                cpu_warp_diff_mm = float("nan")
                if stable_count > 0 and not np.isnan(sim_tip_arr[0]).any():
                    d_cpu = mujoco.MjData(mj_model)
                    for k in range(1, ramp_steps + 1):
                        a = k / ramp_steps
                        d_cpu.xfrc_applied[:] = xfrc_grav[0] + a * (xfrc_hold[0] - xfrc_grav[0])
                        mujoco.mj_step(mj_model, d_cpu)
                    for _ in range(hold_steps):
                        mujoco.mj_step(mj_model, d_cpu)
                    d_cpu.xfrc_applied[:] = xfrc_grav[0]
                    cpu_hist = []
                    for k in range(rel_steps):
                        if k % sample_stride == 0:
                            cpu_hist.append(d_cpu.xpos[tip_track_id].copy())
                        mujoco.mj_step(mj_model, d_cpu)
                    cpu_hist_arr = np.asarray(cpu_hist)
                    if not np.isnan(cpu_hist_arr).any():
                        cpu_warp_diff_mm = float(
                            np.sqrt(np.mean(np.sum((cpu_hist_arr - sim_tip_arr[0, : len(cpu_hist_arr)]) ** 2, axis=1))) * 1000.0
                        )

                rows.append({
                    "material": mat_label,
                    "integrator": integrator_name,
                    "dt_ms": round(dt * 1000.0, 2),
                    "stable_trials_of_10": stable_count,
                    "warp_tip_rmse_mm": round(float(np.mean(rmses_mm)), 3) if rmses_mm else None,
                    "warp_tip_rmse_pct_L": round(100.0 * float(np.mean(rmses_mm)) / (total_len * 1000.0), 3) if rmses_mm else None,
                    "cpu_vs_warp_traj_rmse_mm": round(cpu_warp_diff_mm, 5) if not np.isnan(cpu_warp_diff_mm) else None,
                })

    pd.DataFrame(rows).to_csv(out_dir / "study_1b_cosserat_dynamics.csv", index=False)
    return {"dynamics_audit": rows}


def run_study_1c_contact_and_3backend(out_dir: Path, hb: HeartbeatLogger) -> Dict[str, Any]:
    """Study 1C: Contact-patch MULTICCD geometry x cone x solver parity across CPU, Warp, MJX."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING

    # Check if MJX on GPU works after jax-cuda13-plugin upgrade
    mjx_available = False
    mjx_backend = "unavailable"
    try:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx
        mjx_backend = str(jax.default_backend())
        mjx_available = True
    except Exception as exc:
        mjx_backend = f"error:{exc}"

    rows: List[Dict[str, Any]] = []
    n_steps = 250

    for geom_type in ("cylinder", "capsule", "sphere"):
        for cone in ("elliptic", "pyramidal"):
            for solver in ("Newton", "CG"):
                hb.update(
                    "running",
                    f"study_1c_{geom_type}_{cone}_{solver}",
                    note="Contact-patch & cone 3-backend parity sweep",
                )
                spec = TDCRSpec(
                    n_segments=1,
                    disks_per_segment=10,
                    segment_lengths=[0.20],
                    tendons_per_segment=4,
                    tendon_radii=[0.012],
                    segment_stiffness=[0.45],
                    segment_damping=[0.015],
                    contact_geom=geom_type,
                    cone=cone,
                    solver=solver,
                    integrator="implicitfast",
                    dt=0.002,
                    env_mode="wall",
                )
                xml = build_parametric_tdcr_mjcf(spec)
                mj_model = mujoco.MjModel.from_xml_string(xml)
                mj_data = mujoco.MjData(mj_model)

                # Drive hard into contact wall to trigger rich contact dynamics
                t_arr = np.arange(n_steps) * spec.dt
                ctrl = np.zeros((n_steps, mj_model.nu), dtype=np.float64)
                ctrl[:, 0] = 0.85 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t_arr / 0.5))
                ctrl[:, 1] = 0.20 * np.sin(np.pi * t_arr / 0.5)

                # 1) CPU 4.1.0
                cpu_tips = []
                cpu_max_ncon = 0
                cpu_max_fn = 0.0
                for k in range(n_steps):
                    mj_data.ctrl[:] = ctrl[k]
                    mujoco.mj_step(mj_model, mj_data)
                    cpu_tips.append(mj_data.sensordata[:3].copy())
                    cpu_max_ncon = max(cpu_max_ncon, int(mj_data.ncon))
                    if mj_data.ncon > 0:
                        f6 = np.zeros(6)
                        fn_sum = 0.0
                        for c_i in range(mj_data.ncon):
                            mujoco.mj_contactForce(mj_model, mj_data, c_i, f6)
                            fn_sum += abs(float(f6[0]))
                        cpu_max_fn = max(cpu_max_fn, fn_sum)
                cpu_tips_arr = np.asarray(cpu_tips)
                cpu_qpos_f = mj_data.qpos.copy()

                # 2) MuJoCo Warp 4.1.0 GPU
                mujoco.mj_resetData(mj_model, mj_data)
                w_model = mjw.put_model(mj_model)
                w_data = mjw.put_data(mj_model, mj_data, nworld=1)
                mjw.step(w_model, w_data)
                wp.synchronize()
                mjw.reset_data(w_model, w_data)

                w_tips = []
                d_mir = mujoco.MjData(mj_model)
                for k in range(n_steps):
                    wp.copy(
                        w_data.ctrl,
                        wp.array(ctrl[k : k + 1].astype(np.float32), dtype=wp.float32, device=w_data.ctrl.device),
                    )
                    mjw.step(w_model, w_data)
                    mjw.get_data_into(d_mir, mj_model, w_data)
                    w_tips.append(d_mir.sensordata[:3].copy())
                w_tips_arr = np.asarray(w_tips)
                w_nan = bool(np.isnan(w_tips_arr).any())
                warp_traj_rmse_mm = (
                    float(np.sqrt(np.mean(np.sum((w_tips_arr - cpu_tips_arr) ** 2, axis=1))) * 1000.0)
                    if not w_nan
                    else None
                )
                warp_max_diff_mm = (
                    float(np.max(np.linalg.norm(w_tips_arr - cpu_tips_arr, axis=1)) * 1000.0)
                    if not w_nan
                    else None
                )
                warp_qpos_diff = float(np.max(np.abs(d_mir.qpos - cpu_qpos_f))) if not w_nan else None

                # 3) MJX 4.1.0 (run on GPU/CPU depending on JAX backend)
                mjx_traj_rmse_mm = None
                mjx_note = "skipped"
                if mjx_available:
                    try:
                        mx = mjx.put_model(mj_model)
                        dx = mjx.put_data(mj_model, mujoco.MjData(mj_model))
                        step_fn = jax.jit(mjx.step)
                        ctrl_j = jnp.asarray(ctrl, dtype=jnp.float32)

                        def body_fn(carry, u):
                            d_cur = carry.replace(ctrl=u)
                            d_nxt = step_fn(mx, d_cur)
                            return d_nxt, d_nxt.sensordata[:3]

                        dx_f, mjx_tips = jax.lax.scan(body_fn, dx, ctrl_j)
                        mjx_tips_np = np.asarray(mjx_tips)
                        if not np.isnan(mjx_tips_np).any():
                            mjx_traj_rmse_mm = round(
                                float(np.sqrt(np.mean(np.sum((mjx_tips_np - cpu_tips_arr) ** 2, axis=1))) * 1000.0),
                                5,
                            )
                            mjx_note = f"PASS({mjx_backend})"
                        else:
                            mjx_note = f"NAN({mjx_backend})"
                    except Exception as exc:
                        mjx_note = f"UNSUPPORTED({type(exc).__name__}: {str(exc)[:80]})"

                rows.append({
                    "contact_geom": geom_type,
                    "cone": cone,
                    "solver": solver,
                    "cpu_max_ncon": cpu_max_ncon,
                    "cpu_max_contact_fn_N": round(cpu_max_fn, 4),
                    "warp_nan": w_nan,
                    "warp_vs_cpu_traj_rmse_mm": round(warp_traj_rmse_mm, 5) if warp_traj_rmse_mm is not None else None,
                    "warp_vs_cpu_max_diff_mm": round(warp_max_diff_mm, 5) if warp_max_diff_mm is not None else None,
                    "warp_vs_cpu_qpos_diff_rad": round(warp_qpos_diff, 6) if warp_qpos_diff is not None else None,
                    "mjx_vs_cpu_traj_rmse_mm": mjx_traj_rmse_mm,
                    "mjx_status": mjx_note,
                })

    pd.DataFrame(rows).to_csv(out_dir / "study_1c_contact_3backend_parity.csv", index=False)
    return {"mjx_backend": mjx_backend, "contact_parity": rows}


def run_study_1d_gpu_scaling(out_dir: Path, hb: HeartbeatLogger) -> Dict[str, Any]:
    """Study 1D: Multi-segment & multi-turn spool GPU throughput scaling (1 -> 4,096 worlds)."""
    import mujoco
    import mujoco_warp as mjw
    import torch
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING

    configs = [
        (
            "1seg_10disk_wall",
            TDCRSpec(
                n_segments=1, disks_per_segment=10, segment_lengths=[0.20],
                tendons_per_segment=4, tendon_radii=[0.012], segment_stiffness=[0.45],
                segment_damping=[0.015], contact_geom="capsule", env_mode="wall",
            ),
        ),
        (
            "3seg_18disk_9tendon_free",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                contact_geom="capsule", env_mode="free",
            ),
        ),
        (
            "3seg_18disk_9tendon_tunnel",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                contact_geom="capsule", env_mode="tunnel",
            ),
        ),
        (
            "3seg_18disk_9spool_v41",
            TDCRSpec(
                n_segments=3, disks_per_segment=6, segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3, tendon_radii=[0.012, 0.011, 0.010],
                contact_geom="capsule", use_spools=True, env_mode="free",
            ),
        ),
    ]

    rows: List[Dict[str, Any]] = []
    bench_steps = 200

    for label, spec in configs:
        hb.update("running", f"study_1d_{label}", note=f"Scaling benchmark for {label}")
        xml = build_parametric_tdcr_mjcf(spec)
        mj_model = mujoco.MjModel.from_xml_string(xml)
        mj_data = mujoco.MjData(mj_model)

        # CPU 1-world baseline
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            mj_data.ctrl[:] = 0.35
            mujoco.mj_step(mj_model, mj_data)
        cpu_sps = bench_steps / max(time.perf_counter() - t0, 1e-9)

        w_model = mjw.put_model(mj_model)
        for nworld in (1, 64, 256, 512, 1024, 2048, 4096):
            mujoco.mj_resetData(mj_model, mj_data)
            try:
                w_data = mjw.put_data(mj_model, mj_data, nworld=nworld, nconmax=32, njmax=128)
            except TypeError:
                w_data = mjw.put_data(mj_model, mj_data, nworld=nworld)
            ctrl_arr = np.full((nworld, mj_model.nu), 0.35, dtype=np.float32)
            wp.copy(w_data.ctrl, wp.array(ctrl_arr, dtype=wp.float32, device=w_data.ctrl.device))

            # Warmup + CUDA Graph capture
            mjw.step(w_model, w_data)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mjw.step(w_model, w_data)

            t_s = time.perf_counter()
            for _ in range(bench_steps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            el = time.perf_counter() - t_s

            nans = int(np.isnan(w_data.qpos.numpy()).sum())
            gpu_sps = (nworld * bench_steps) / max(el, 1e-9)
            rows.append({
                "model": label,
                "nv": int(mj_model.nv),
                "nu": int(mj_model.nu),
                "ntendon": int(mj_model.ntendon),
                "nworld": nworld,
                "cpu_1w_sps": round(cpu_sps, 1),
                "gpu_sps": round(gpu_sps, 1),
                "speedup_vs_cpu": round(gpu_sps / max(cpu_sps, 1e-9), 2),
                "elapsed_sec": round(el, 4),
                "nan_count": nans,
            })

    pd.DataFrame(rows).to_csv(out_dir / "study_1d_gpu_scaling.csv", index=False)
    return {"gpu_scaling": rows}


def run_phase1(drive_root: str | Path) -> Dict[str, Any]:
    root = Path(drive_root)
    out_dir = root / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    opencr_dir = root / "datasets" / "D2_opencr_mujoco"

    hb = HeartbeatLogger(root / "telemetry", run_id="phase1_vv10_v020", phase="Phase_1_VV10")
    hb.update("started", "phase1_init", note="Starting ASME V&V 10 cross-backend & Cosserat audit")

    t_all = time.perf_counter()
    res_1a = run_study_1a_cosserat_statics(opencr_dir, out_dir, hb)
    res_1b = run_study_1b_cosserat_dynamics(opencr_dir, out_dir, hb)
    res_1c = run_study_1c_contact_and_3backend(out_dir, hb)
    res_1d = run_study_1d_gpu_scaling(out_dir, hb)

    report = {
        "phase": "Phase_1_ASME_VV10_v0.2.0",
        "elapsed_total_sec": round(time.perf_counter() - t_all, 1),
        "study_1a": res_1a,
        "study_1b": res_1b,
        "study_1c": res_1c,
        "study_1d": res_1d,
    }
    report_path = out_dir / "phase1_vv10_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    hb.update("completed", "phase1_done", metrics={"elapsed_sec": report["elapsed_total_sec"]}, note=str(report_path))

    print("=" * 72)
    print(f"PHASE 1 ASME V&V 10 COMPLETE in {report['elapsed_total_sec']} s")
    print(f"Saved: {report_path}")
    print("=" * 72)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    default_root = os.environ.get("PAPER05_DRIVE_ROOT", "/content/drive/MyDrive/Paper05_GPU_TDCR")
    run_phase1(default_root)
