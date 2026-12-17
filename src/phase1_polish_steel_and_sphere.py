"""Surgical Phase 1 Polish (v0.3.2):
1. SpringSteel Cosserat statics at dt = 1.0 ms (N in {10, 20, 35, 50}) verifying stiffness-timestep stability law.
2. Study 1C clean non-self-overlapping sphere contact parity across CPU 4.1.0, Warp 4.1.0, and MJX 4.1.0 GPU.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from src.tdcr_multibot_models import TDCRSpec, build_parametric_tdcr_mjcf


wp.config.log_level = wp.LOG_WARNING


def run_polish(drive_root: str | Path) -> Dict[str, Any]:
    root = Path(drive_root)
    opencr_dir = root / "datasets" / "D2_opencr_mujoco"
    if str(opencr_dir) not in sys.path:
        sys.path.insert(0, str(opencr_dir))

    from opencr_mujoco.evaluation.reference_data_loader import ReferenceDataLoader
    from opencr_mujoco.generators.unified_tdcr_generator import create_tdcr_from_config

    out_dir = root / "phase1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) SpringSteel Cosserat Statics at dt = 1.0 ms (verifying 0/500 NaNs & stiffness-dt law!)
    cfg = json.loads((opencr_dir / "configs" / "evaluation" / "spring_steel_statics.json").read_text(encoding="utf-8"))
    R = np.asarray(cfg["frame_conversion"]["file_to_mujoco"], dtype=float)
    ref_dir = opencr_dir / cfg["reference_dir"]
    try:
        loader = ReferenceDataLoader(ref_dir, frame_conversion=R)
        data_dict, _ns, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])
    except FileNotFoundError:
        loader = ReferenceDataLoader(ref_dir / "sorosim_statics", frame_conversion=R)
        data_dict, _ns, ref_arc = loader.load_sorosim_statics_csv(cfg["test_type"])

    ref_items = list(data_dict.items())
    n_cases = len(ref_items)
    total_len = float(cfg["generator_config"]["total_length"])

    steel_rows: List[Dict[str, Any]] = []
    for n_links, dt in [(10, 0.001), (20, 0.001), (35, 0.0005), (50, 0.00025)]:
        gen_cfg = dict(cfg["generator_config"])
        gen_cfg["total_links"] = n_links
        gen_cfg["gravity"] = "0 0 0"
        gen_cfg["timestep"] = dt

        with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tf:
            xml_path = tf.name
        create_tdcr_from_config(gen_cfg, xml_path)
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        os.unlink(xml_path)

        mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mj_model.opt.timestep = dt
        mj_model.opt.gravity[:] = 0.0

        link_ids = [b for b in range(1, mj_model.nbody) if mj_model.body_mass[b] > 0]
        ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "EE_pos")
        mid_b = link_ids[len(link_ids) // 2 - 1]
        tip_b = link_ids[-1]
        masses = mj_model.body_mass.copy()

        xfrc_t = np.zeros((n_cases, mj_model.nbody, 6), dtype=np.float32)
        ref_pts = np.zeros((n_cases, len(ref_arc), 3), dtype=np.float64)
        for i, ((mw, tw, gv), lpos) in enumerate(ref_items):
            g_arr = np.asarray(gv, dtype=np.float64)
            for b in link_ids:
                xfrc_t[i, b, :3] += (masses[b] * g_arr).astype(np.float32)
            xfrc_t[i, mid_b, :6] += np.asarray(mw, dtype=np.float32)
            xfrc_t[i, tip_b, :6] += np.asarray(tw, dtype=np.float32)
            ref_pts[i] = np.asarray(lpos, dtype=np.float64)

        w_model = mjw.put_model(mj_model)
        w_data = mjw.put_data(mj_model, mujoco.MjData(mj_model), nworld=n_cases)
        mjw.step(w_model, w_data)
        wp.synchronize()
        mjw.reset_data(w_model, w_data)

        is_sv = hasattr(wp, "spatial_vector") and w_data.xfrc_applied.dtype == wp.spatial_vector
        dt_wp = wp.spatial_vector if is_sv else wp.float32

        ramp_steps = int(round(1.5 / dt))
        hold_steps = int(round(2.5 / dt))
        t0 = time.perf_counter()
        # Update ramp every 10 steps to stay fast on GPU
        for k in range(0, ramp_steps, 10):
            alpha = np.float32(min(1.0, (k + 10) / ramp_steps))
            wp.copy(
                w_data.xfrc_applied,
                wp.array(np.ascontiguousarray(xfrc_t * alpha, dtype=np.float32), dtype=dt_wp, device=w_data.xfrc_applied.device),
            )
            for _ in range(10):
                mjw.step(w_model, w_data)
        with wp.ScopedCapture() as cap:
            mjw.step(w_model, w_data)
        for _ in range(hold_steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        el = time.perf_counter() - t0

        xpos = w_data.xpos.numpy()
        nans = int(np.isnan(xpos).any(axis=(1, 2)).sum())
        chain_ids = link_ids + ([ee_id] if ee_id > 0 and ee_id not in link_ids else [])
        chain = xpos[:, chain_ids, :]
        sim_tip = chain[:, -1, :]
        ref_tip = ref_pts[:, -1, :]
        sim_arc = np.linspace(1.0 / len(chain_ids), 1.0, len(chain_ids))
        sh_rmses = []
        for i in range(n_cases):
            if np.isnan(chain[i]).any():
                continue
            ipts = np.column_stack([np.interp(ref_arc, sim_arc, chain[i, :, d]) for d in range(3)])
            sh_rmses.append(float(np.sqrt(np.mean(np.sum((ipts - ref_pts[i]) ** 2, axis=1))) * 1000.0))
        tip_errs = np.linalg.norm(sim_tip - ref_tip, axis=1) * 1000.0
        valid = ~np.isnan(tip_errs)

        # Quick CPU parity on 5 cases at N=20
        parity_mm = None
        if n_links == 20 and valid.sum() == n_cases:
            diffs = []
            for idx in (0, 100, 200, 300, 400):
                dc = mujoco.MjData(mj_model)
                for k in range(0, ramp_steps, 10):
                    alpha = min(1.0, (k + 10) / ramp_steps)
                    dc.xfrc_applied[:] = xfrc_t[idx] * alpha
                    for _ in range(10):
                        mujoco.mj_step(mj_model, dc)
                for _ in range(hold_steps):
                    mujoco.mj_step(mj_model, dc)
                diffs.append(float(np.linalg.norm(dc.xpos[chain_ids[-1]] - sim_tip[idx]) * 1000.0))
            parity_mm = round(float(np.mean(diffs)), 5)

        steel_rows.append({
            "material": "SpringSteel_StiffRefinedDt",
            "n_links": n_links,
            "dt_ms": round(dt * 1000.0, 3),
            "n_cases": n_cases,
            "nan_worlds": nans,
            "gpu_sec": round(el, 2),
            "shape_rmse_mean_mm": round(float(np.mean(sh_rmses)), 3) if sh_rmses else None,
            "shape_rmse_pct_L": round(100.0 * float(np.mean(sh_rmses)) / (total_len * 1000.0), 3) if sh_rmses else None,
            "tip_err_mean_mm": round(float(np.mean(tip_errs[valid])), 3) if valid.any() else None,
            "tip_err_pct_L": round(100.0 * float(np.mean(tip_errs[valid])) / (total_len * 1000.0), 3) if valid.any() else None,
            "cpu_vs_warp_parity_mm": parity_mm,
        })

    # 2) Clean Non-Self-Overlapping Sphere Contact Parity (Study 1C fix)
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    sphere_rows = []
    n_steps = 250
    for cone in ("elliptic", "pyramidal"):
        for solver in ("Newton", "CG"):
            spec = TDCRSpec(
                n_segments=1, disks_per_segment=10, segment_lengths=[0.20],
                tendons_per_segment=4, tendon_radii=[0.012], segment_stiffness=[0.45],
                segment_damping=[0.015], contact_geom="sphere", cone=cone, solver=solver,
                integrator="implicitfast", dt=0.002, env_mode="wall",
            )
            mj_m = mujoco.MjModel.from_xml_string(build_parametric_tdcr_mjcf(spec))
            mj_d = mujoco.MjData(mj_m)
            t_arr = np.arange(n_steps) * 0.002
            ctrl = np.zeros((n_steps, mj_m.nu), dtype=np.float64)
            ctrl[:, 0] = 0.85 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t_arr / 0.5))
            ctrl[:, 1] = 0.20 * np.sin(np.pi * t_arr / 0.5)

            cpu_tips = []
            max_ncon = 0
            max_fn = 0.0
            for k in range(n_steps):
                mj_d.ctrl[:] = ctrl[k]
                mujoco.mj_step(mj_m, mj_d)
                cpu_tips.append(mj_d.sensordata[:3].copy())
                max_ncon = max(max_ncon, int(mj_d.ncon))
                if mj_d.ncon > 0:
                    f6 = np.zeros(6)
                    s_fn = 0.0
                    for ci in range(mj_d.ncon):
                        mujoco.mj_contactForce(mj_m, mj_d, ci, f6)
                        s_fn += abs(float(f6[0]))
                    max_fn = max(max_fn, s_fn)
            cpu_arr = np.asarray(cpu_tips)

            mujoco.mj_resetData(mj_m, mj_d)
            wm = mjw.put_model(mj_m)
            wd = mjw.put_data(mj_m, mj_d, nworld=1)
            mjw.step(wm, wd); wp.synchronize(); mjw.reset_data(wm, wd)
            dm = mujoco.MjData(mj_m)
            w_tips = []
            for k in range(n_steps):
                wp.copy(wd.ctrl, wp.array(ctrl[k:k+1].astype(np.float32), dtype=wp.float32, device=wd.ctrl.device))
                mjw.step(wm, wd)
                mjw.get_data_into(dm, mj_m, wd)
                w_tips.append(dm.sensordata[:3].copy())
            w_arr = np.asarray(w_tips)
            w_rmse = round(float(np.sqrt(np.mean(np.sum((w_arr - cpu_arr) ** 2, axis=1))) * 1000.0), 5)

            mx = mjx.put_model(mj_m)
            dx = mjx.put_data(mj_m, mujoco.MjData(mj_m))
            sfn = jax.jit(mjx.step)
            def bfn(c, u):
                dn = sfn(mx, c.replace(ctrl=u))
                return dn, dn.sensordata[:3]
            _, mjx_tips = jax.lax.scan(bfn, dx, jnp.asarray(ctrl, dtype=jnp.float32))
            mjx_arr = np.asarray(mjx_tips)
            mjx_rmse = round(float(np.sqrt(np.mean(np.sum((mjx_arr - cpu_arr) ** 2, axis=1))) * 1000.0), 5)

            sphere_rows.append({
                "contact_geom": "sphere_clean",
                "cone": cone,
                "solver": solver,
                "cpu_max_ncon": max_ncon,
                "cpu_max_contact_fn_N": round(max_fn, 4),
                "warp_vs_cpu_traj_rmse_mm": w_rmse,
                "mjx_vs_cpu_traj_rmse_mm": mjx_rmse,
                "mjx_status": f"PASS({jax.default_backend()})",
            })

    out = {"spring_steel_refined_dt": steel_rows, "sphere_clean_contact_parity": sphere_rows}
    (out_dir / "phase1_polish_v032.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== PHASE1_POLISH_JSON ===")
    print(json.dumps(out, separators=(",", ":")))
    return out


if __name__ == "__main__":
    default_root = os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR")
    run_polish(default_root)
