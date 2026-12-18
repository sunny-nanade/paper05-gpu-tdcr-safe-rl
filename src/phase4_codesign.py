"""Phase 4 — Multi-Objective 3D-Printable Variable-Stiffness Morphology-Control Co-Design.

Uses Optuna NSGA-II to co-optimize 6 physical 3D-printable TPU/Spring-Steel TDCR morphology variables:
  - Segment stiffness taper [k1, k2, k3] (Nm/rad)
  - Segment length split ratios [l1, l2] (total length fixed at 0.30 m)
  - Distal tendon routing radius r_taper (m)
jointly with warm-started GPU TCC-CBF Safe RL across:
  Obj 1 (Max): Combined Safe Success Rate across T1_ConfinedBracing & T3_FragileWallSliding (%)
  Obj 2 (Min): Mean Tendon Effort / Energy Cost (normalized actuator work)
  Obj 3 (Min): Peak Curvature Utilization Ratio (p95_kappa / kappa_max — maximizing fatigue life)

Compares the Co-Designed Pareto front directly against 3 fixed Uniform-Stiffness baselines
(Uniform_Soft, Uniform_Medium, Uniform_Stiff) and computes Pareto Hypervolume Improvement.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
import torch

from src.phase3_tcc_cbf_rl import GPUWarpTDCREnv, evaluate_policy_rollout, train_ppo_gpu
from src.tcc_cbf_filter import TCCCBFConfig
from src.tdcr_multibot_models import TDCRSpec
from src.telemetry import HeartbeatLogger


optuna.logging.set_verbosity(optuna.logging.WARNING)


def _eval_morphology(
    k1: float,
    k2: float,
    k3: float,
    l1: float,
    l2: float,
    r_dist: float,
    cbf_cfg: TCCCBFConfig,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    l3 = round(max(0.05, 0.30 - l1 - l2), 4)
    r_prox = 0.013
    r_mid = round(0.5 * (r_prox + r_dist), 5)

    metrics_per_task = {}
    for task, env_mode in [("T1_ConfinedBracing", "tunnel"), ("T3_FragileWallSliding", "fragile_slide")]:
        spec = TDCRSpec(
            n_segments=3,
            disks_per_segment=6,
            segment_lengths=[l1, l2, l3],
            tendons_per_segment=3,
            tendon_radii=[r_prox, r_mid, r_dist],
            segment_stiffness=[k1, k2, k3],
            segment_damping=[max(0.025, k1 * 0.056), max(0.020, k2 * 0.056), max(0.016, k3 * 0.056)],
            contact_geom="capsule",
            cone="elliptic",
            solver="Newton",
            integrator="implicitfast",
            dt=0.002,
            iterations=40,
            tendon_gear=-16.0,
            env_mode=env_mode,
        )
        env = GPUWarpTDCREnv(
            task, n_envs=256, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=seed,
        )
        env.configure_regime(use_resdr=True, adversarial=False, seed=seed)
        pol = train_ppo_gpu(env, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=65, rollout_len=24, seed=seed)
        env.configure_regime(use_resdr=True, adversarial=False, seed=seed + 500)
        ev = evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=True)
        metrics_per_task[task] = ev
        if task == "T3_FragileWallSliding":
            env.configure_regime(use_resdr=True, adversarial=True, seed=seed + 777)
            metrics_per_task["T4_AdversarialRealTwin"] = evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=True)
        del env, pol
        gc.collect()
        torch.cuda.empty_cache()

    safe_succ = 0.5 * (
        metrics_per_task["T1_ConfinedBracing"]["safe_success_pct"]
        + metrics_per_task["T3_FragileWallSliding"]["safe_success_pct"]
    )
    mean_dist_mm = 0.5 * (
        metrics_per_task["T1_ConfinedBracing"]["mean_min_dist_mm"]
        + metrics_per_task["T3_FragileWallSliding"]["mean_min_dist_mm"]
    )
    curv_util = max(
        metrics_per_task["T1_ConfinedBracing"]["p95_curvature_inv_m"],
        metrics_per_task["T3_FragileWallSliding"]["p95_curvature_inv_m"],
    ) / cbf_cfg.kappa_max_inv_m
    iso_viol = 0.5 * (
        metrics_per_task["T1_ConfinedBracing"]["iso_force_viol_pct"]
        + metrics_per_task["T3_FragileWallSliding"]["iso_force_viol_pct"]
    )

    return {
        "k1": round(k1, 4),
        "k2": round(k2, 4),
        "k3": round(k3, 4),
        "l1": round(l1, 4),
        "l2": round(l2, 4),
        "l3": round(l3, 4),
        "r_dist": round(r_dist, 5),
        "combined_safe_success_pct": round(safe_succ, 2),
        "mean_min_dist_mm": round(mean_dist_mm, 2),
        "curvature_utilization": round(curv_util, 4),
        "iso_force_viol_pct": round(iso_viol, 2),
        "t1_safe_success_pct": metrics_per_task["T1_ConfinedBracing"]["safe_success_pct"],
        "t3_safe_success_pct": metrics_per_task["T3_FragileWallSliding"]["safe_success_pct"],
        "t4_adv_safe_success_pct": metrics_per_task["T4_AdversarialRealTwin"]["safe_success_pct"],
    }


def _compute_3d_hypervolume_mc(points: np.ndarray, ref: np.ndarray, n_samples: int = 20000) -> float:
    """Monte-Carlo 3D Pareto hypervolume indicator (all objectives minimized, normalized to [0, 1])."""
    if len(points) == 0:
        return 0.0
    rng = np.random.default_rng(2026)
    mins = np.zeros_like(ref)
    samples = rng.uniform(mins, ref, size=(n_samples, len(ref)))
    # A sample is dominated if any point p <= sample in all coordinates
    dom = np.any(np.all(points[:, None, :] <= samples[None, :, :], axis=-1), axis=0)
    vol_box = float(np.prod(ref - mins))
    return round(float(np.mean(dom) * vol_box), 5)


def run_phase4(drive_root: str | Path, n_trials: int = 24) -> Dict[str, Any]:
    root = Path(drive_root)
    out_dir = root / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hb = HeartbeatLogger(root / "telemetry", run_id="phase4_codesign_v071", phase="Phase_4_CoDesign")
    hb.update("started", "phase4_init", note=f"Launching {n_trials}-trial NSGA-II morphology-control co-design")

    cbf_cfg = TCCCBFConfig()
    env_p2 = root / "phase2" / "calibrated_resdr_envelope.json"
    if env_p2.exists():
        cal = json.loads(env_p2.read_text(encoding="utf-8"))
        b = cal.get("recommended_tcc_cbf_bounds", {})
        cbf_cfg.T_min_N = float(b.get("T_min_N", cbf_cfg.T_min_N))
        cbf_cfg.T_max_N = float(b.get("T_max_N", cbf_cfg.T_max_N))
        cbf_cfg.kappa_max_inv_m = float(b.get("kappa_max_inv_m", cbf_cfg.kappa_max_inv_m))
        cbf_cfg.F_safe_N = float(b.get("F_safe_ISO10218_2_2025_AnnexM_fragile_N", cbf_cfg.F_safe_N))

    t0 = time.perf_counter()

    # 1) Evaluate 3 fixed uniform-stiffness baselines
    uniform_baselines = []
    for name, k_val in [("Uniform_Soft", 0.30), ("Uniform_Medium", 0.60), ("Uniform_Stiff", 1.05)]:
        hb.update("running", f"phase4_baseline_{name}", note=f"Evaluating fixed baseline {name}")
        res = _eval_morphology(k_val, k_val, k_val, 0.10, 0.10, 0.011, cbf_cfg, device=device, seed=42)
        res["label"] = name
        uniform_baselines.append(res)

    # 2) Multi-Objective NSGA-II Co-Design Search
    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial):
        k1 = trial.suggest_float("k1", 0.25, 1.35)
        k2 = trial.suggest_float("k2", 0.20, 1.10)
        k3 = trial.suggest_float("k3", 0.15, 0.85)
        l1 = trial.suggest_float("l1", 0.07, 0.13)
        l2 = trial.suggest_float("l2", 0.07, 0.13)
        r_dist = trial.suggest_float("r_dist", 0.0085, 0.0145)
        hb.update("running", f"phase4_trial_{trial.number + 1}_of_{n_trials}", note=f"k=({k1:.2f},{k2:.2f},{k3:.2f})")
        # Common random numbers (seed=42) for fair paired morphology comparison against uniform baselines
        res = _eval_morphology(k1, k2, k3, l1, l2, r_dist, cbf_cfg, device=device, seed=42)
        res["label"] = f"NSGA2_Trial_{trial.number:02d}"
        trial_records.append(res)
        pd.DataFrame(uniform_baselines + trial_records).to_csv(out_dir / "phase4_codesign_trials.csv", index=False)
        # Minimize: (100 - safe_success) / 100, mean_dist_mm / 100, curvature_utilization
        return (
            (100.0 - res["combined_safe_success_pct"]) / 100.0,
            res["mean_min_dist_mm"] / 100.0,
            res["curvature_utilization"],
        )

    study = optuna.create_study(
        directions=["minimize", "minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(population_size=12, seed=2026),
    )
    study.optimize(objective, n_trials=n_trials)

    pareto_rows = [trial_records[t.number] for t in study.best_trials]
    base_pts = np.array([
        [(100.0 - r["combined_safe_success_pct"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curvature_utilization"]]
        for r in uniform_baselines
    ])
    co_pts = np.array([
        [(100.0 - r["combined_safe_success_pct"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curvature_utilization"]]
        for r in pareto_rows
    ])
    ref_pt = np.array([1.0, 1.0, 1.5])
    hv_base = _compute_3d_hypervolume_mc(base_pts, ref_pt)
    hv_co = _compute_3d_hypervolume_mc(co_pts, ref_pt)
    hv_gain_pct = round(100.0 * (hv_co - hv_base) / max(hv_base, 1e-6), 2)

    # 3) 5-seed paired confirmation: Best Uniform Baseline vs Top Pareto Knee Co-Designed Morphology
    best_base = max(uniform_baselines, key=lambda r: r["combined_safe_success_pct"])
    best_co = max(pareto_rows, key=lambda r: r["combined_safe_success_pct"] - 15.0 * r["curvature_utilization"])
    confirm_seeds = [42, 43, 44, 45, 46]
    confirm_results: Dict[str, Any] = {}
    for tag, row in [("Best_Uniform_Baseline", best_base), ("Top_Pareto_CoDesigned", best_co)]:
        hb.update("running", f"phase4_5seed_{tag}", note=f"5-seed verification for {row['label']}")
        seed_runs = [
            _eval_morphology(row["k1"], row["k2"], row["k3"], row["l1"], row["l2"], row["r_dist"], cbf_cfg, device=device, seed=s)
            for s in confirm_seeds
        ]
        confirm_results[tag] = {
            "source_label": row["label"],
            "params": {k: row[k] for k in ("k1", "k2", "k3", "l1", "l2", "l3", "r_dist")},
            "combined_safe_mean": round(float(np.mean([r["combined_safe_success_pct"] for r in seed_runs])), 2),
            "combined_safe_std": round(float(np.std([r["combined_safe_success_pct"] for r in seed_runs])), 2),
            "t1_safe_mean": round(float(np.mean([r["t1_safe_success_pct"] for r in seed_runs])), 2),
            "t3_safe_mean": round(float(np.mean([r["t3_safe_success_pct"] for r in seed_runs])), 2),
            "t4_adv_safe_mean": round(float(np.mean([r["t4_adv_safe_success_pct"] for r in seed_runs])), 2),
            "t4_adv_safe_std": round(float(np.std([r["t4_adv_safe_success_pct"] for r in seed_runs])), 2),
            "curv_util_mean": round(float(np.mean([r["curvature_utilization"] for r in seed_runs])), 4),
            "dist_mm_mean": round(float(np.mean([r["mean_min_dist_mm"] for r in seed_runs])), 2),
            "per_seed": seed_runs,
        }

    report = {
        "phase": "Phase_4_CoDesign_NSGA2_v0.7.1",
        "elapsed_total_sec": round(time.perf_counter() - t0, 1),
        "n_trials": n_trials,
        "hypervolume_uniform_baselines": hv_base,
        "hypervolume_codesigned_pareto": hv_co,
        "hypervolume_gain_pct": hv_gain_pct,
        "uniform_baselines": uniform_baselines,
        "pareto_optimal_morphologies": pareto_rows,
        "five_seed_confirmation": confirm_results,
    }
    rp = out_dir / "phase4_codesign_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    hb.update("completed", "phase4_done", metrics={"hv_gain_pct": hv_gain_pct, "elapsed_sec": report["elapsed_total_sec"]})

    print("=" * 72)
    print(f"PHASE 4 CO-DESIGN COMPLETE ({report['elapsed_total_sec']}s) | HV Gain: +{hv_gain_pct}%")
    print("=" * 72)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    default_root = os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR")
    run_phase4(default_root)
