"""Hardening Module H3 — Deepened 48-Trial NSGA-II Co-Design + 10-Seed Paired Wilcoxon Confirmation.

Addresses Phase 4 reviewer depth:
  - 48 NSGA-II trials (4 full generations of population 12) at converged n_iters=90
  - Common random numbers (seed=42) during evolutionary ranking
  - Independent 10-seed (seeds 42..51) paired confirmation with exact Wilcoxon signed-rank p-value
    comparing Best_Uniform_Baseline vs. Top_Pareto_CoDesigned across T1, T3, and zero-shot T4!
  - Saves best uniform & top co-designed T3 checkpoints + params for Side-by-Side 3D Video 5!
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import torch
from scipy import stats

from src.phase3_tcc_cbf_rl import GPUWarpTDCREnv, _iqm_ci as _rliable_iqm_ci, evaluate_policy_rollout, train_ppo_gpu
from src.phase4_codesign import _compute_3d_hypervolume_mc
from src.tcc_cbf_filter import TCCCBFConfig
from src.tdcr_multibot_models import TDCRSpec
from src.telemetry import HeartbeatLogger

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _eval_morph_v2(
    k1: float, k2: float, k3: float, l1: float, l2: float, r_dist: float,
    cbf_cfg: TCCCBFConfig, device: torch.device, seed: int = 42, n_iters: int = 90,
    save_t3_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    l3 = round(max(0.05, 0.30 - l1 - l2), 4)
    r_prox = 0.013
    r_mid = round(0.5 * (r_prox + r_dist), 5)

    metrics = {}
    for task, env_mode in [("T1_ConfinedBracing", "tunnel"), ("T3_FragileWallSliding", "fragile_slide")]:
        spec = TDCRSpec(
            n_segments=3, disks_per_segment=6, segment_lengths=[l1, l2, l3],
            tendons_per_segment=3, tendon_radii=[r_prox, r_mid, r_dist],
            segment_stiffness=[k1, k2, k3],
            segment_damping=[max(0.025, k1 * 0.056), max(0.020, k2 * 0.056), max(0.016, k3 * 0.056)],
            contact_geom="capsule", cone="elliptic", solver="Newton", integrator="implicitfast",
            dt=0.002, iterations=40, tendon_gear=-16.0, env_mode=env_mode,
        )
        env = GPUWarpTDCREnv(task, n_envs=256, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=seed)
        env.configure_regime(use_resdr=True, adversarial=False, seed=seed)
        pol = train_ppo_gpu(env, apply_cbf=True, robust_cbf=True, use_lagrangian=False, n_iters=n_iters, rollout_len=24, seed=seed)
        if task == "T3_FragileWallSliding" and save_t3_ckpt is not None:
            torch.save(pol.state_dict(), save_t3_ckpt)
        env.configure_regime(use_resdr=False, adversarial=False, seed=seed + 1000)
        metrics[task] = evaluate_policy_rollout(env, pol, apply_cbf=True, robust_cbf=True)
        if task == "T3_FragileWallSliding":
            env_t4 = GPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, spec=spec, cbf_cfg=cbf_cfg, device=device, seed=seed + 999)
            env_t4.configure_regime(use_resdr=True, adversarial=True, seed=seed + 2000)
            metrics["T4_AdversarialRealTwin"] = evaluate_policy_rollout(env_t4, pol, apply_cbf=True, robust_cbf=True)
            del env_t4
        del env, pol
        gc.collect()
        torch.cuda.empty_cache()

    safe_succ = 0.5 * (metrics["T1_ConfinedBracing"]["safe_success_pct"] + metrics["T3_FragileWallSliding"]["safe_success_pct"])
    mean_dist = 0.5 * (metrics["T1_ConfinedBracing"]["mean_min_dist_mm"] + metrics["T3_FragileWallSliding"]["mean_min_dist_mm"])
    curv_util = max(metrics["T1_ConfinedBracing"]["p95_curvature_inv_m"], metrics["T3_FragileWallSliding"]["p95_curvature_inv_m"]) / cbf_cfg.kappa_max_inv_m
    iso_viol = 0.5 * (metrics["T1_ConfinedBracing"]["iso_force_viol_pct"] + metrics["T3_FragileWallSliding"]["iso_force_viol_pct"])

    return {
        "k1": round(k1, 4), "k2": round(k2, 4), "k3": round(k3, 4),
        "l1": round(l1, 4), "l2": round(l2, 4), "l3": round(l3, 4), "r_dist": round(r_dist, 5),
        "combined_safe_success_pct": round(safe_succ, 2),
        "mean_min_dist_mm": round(mean_dist, 2),
        "curvature_utilization": round(curv_util, 4),
        "iso_force_viol_pct": round(iso_viol, 2),
        "t1_safe_success_pct": metrics["T1_ConfinedBracing"]["safe_success_pct"],
        "t3_safe_success_pct": metrics["T3_FragileWallSliding"]["safe_success_pct"],
        "t4_adv_safe_success_pct": metrics["T4_AdversarialRealTwin"]["safe_success_pct"],
        "t4_iso_viol_pct": metrics["T4_AdversarialRealTwin"]["iso_force_viol_pct"],
    }


def run_phase4_v2(drive_root: str | Path, n_trials: int = 48) -> Dict[str, Any]:
    root = Path(drive_root)
    out_dir = root / "hardening"
    ckpt_dir = root / "checkpoints" / "phase4_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hb = HeartbeatLogger(root / "telemetry", run_id="phase4_codesign_v2", phase="Phase_4_H3_48Trials")
    cbf_cfg = TCCCBFConfig()
    t0 = time.perf_counter()

    # 1. Fixed uniform baselines
    uniform_baselines = []
    for name, k_val in [("Uniform_Soft", 0.30), ("Uniform_Medium", 0.60), ("Uniform_Stiff", 1.05)]:
        hb.update("running", f"h3_base_{name}", note=f"Evaluating {name}")
        r = _eval_morph_v2(k_val, k_val, k_val, 0.10, 0.10, 0.011, cbf_cfg, device, seed=42, n_iters=90)
        r["label"] = name
        uniform_baselines.append(r)
        print(f"[H3 BASE] {name}: comb={r['combined_safe_success_pct']}% T1={r['t1_safe_success_pct']}% T3={r['t3_safe_success_pct']}% T4={r['t4_adv_safe_success_pct']}%")

    # 2. 48-trial NSGA-II (4 full generations of pop 12)
    trials: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial):
        k1 = trial.suggest_float("k1", 0.25, 1.35)
        k2 = trial.suggest_float("k2", 0.20, 1.10)
        k3 = trial.suggest_float("k3", 0.15, 0.85)
        l1 = trial.suggest_float("l1", 0.07, 0.13)
        l2 = trial.suggest_float("l2", 0.07, 0.13)
        r_dist = trial.suggest_float("r_dist", 0.0085, 0.0145)
        hb.update("running", f"h3_trial_{trial.number + 1}_of_{n_trials}", note=f"k=({k1:.2f},{k2:.2f},{k3:.2f})")
        r = _eval_morph_v2(k1, k2, k3, l1, l2, r_dist, cbf_cfg, device, seed=42, n_iters=90)
        r["label"] = f"NSGA2_Trial_{trial.number:02d}"
        trials.append(r)
        pd.DataFrame(uniform_baselines + trials).to_csv(out_dir / "phase4_v2_48trials.csv", index=False)
        print(f"[H3 T{trial.number:02d}/{n_trials}] k=({k1:.2f},{k2:.2f},{k3:.2f}) comb={r['combined_safe_success_pct']}% T4={r['t4_adv_safe_success_pct']}% curv={r['curvature_utilization']}")
        return ((100.0 - r["combined_safe_success_pct"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curvature_utilization"])

    study = optuna.create_study(
        directions=["minimize", "minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(population_size=12, seed=2026),
    )
    study.optimize(objective, n_trials=n_trials)

    pareto_rows = [trials[t.number] for t in study.best_trials]
    base_pts = np.array([[(100.0 - r["combined_safe_success_pct"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curvature_utilization"]] for r in uniform_baselines])
    co_pts = np.array([[(100.0 - r["combined_safe_success_pct"]) / 100.0, r["mean_min_dist_mm"] / 100.0, r["curvature_utilization"]] for r in pareto_rows])
    ref_pt = np.array([1.0, 1.0, 1.5])
    hv_base = _compute_3d_hypervolume_mc(base_pts, ref_pt)
    hv_co = _compute_3d_hypervolume_mc(co_pts, ref_pt)
    hv_gain = round(100.0 * (hv_co - hv_base) / max(hv_base, 1e-6), 2)

    # 3. 10-Seed Paired Confirmation with Wilcoxon signed-rank test!
    best_base = max(uniform_baselines, key=lambda r: r["combined_safe_success_pct"])
    best_co = max(pareto_rows, key=lambda r: r["combined_safe_success_pct"] - 12.0 * r["curvature_utilization"])
    confirm_seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    confirm: Dict[str, Any] = {}
    for tag, row in [("Best_Uniform_Baseline", best_base), ("Top_Pareto_CoDesigned", best_co)]:
        hb.update("running", f"h3_10seed_{tag}", note=f"10-seed paired confirmation for {row['label']}")
        runs = []
        for idx, s in enumerate(confirm_seeds):
            ck = (ckpt_dir / f"{tag}_t3_seed42.pt") if idx == 0 else None
            runs.append(_eval_morph_v2(row["k1"], row["k2"], row["k3"], row["l1"], row["l2"], row["r_dist"], cbf_cfg, device, seed=s, n_iters=90, save_t3_ckpt=ck))
        confirm[tag] = {
            "source_label": row["label"],
            "params": {k: row[k] for k in ("k1", "k2", "k3", "l1", "l2", "l3", "r_dist")},
            "combined_safe_iqm": _rliable_iqm_ci([r["combined_safe_success_pct"] for r in runs]),
            "t1_safe_iqm": _rliable_iqm_ci([r["t1_safe_success_pct"] for r in runs]),
            "t3_safe_iqm": _rliable_iqm_ci([r["t3_safe_success_pct"] for r in runs]),
            "t4_adv_safe_iqm": _rliable_iqm_ci([r["t4_adv_safe_success_pct"] for r in runs]),
            "curv_util_mean": round(float(np.mean([r["curvature_utilization"] for r in runs])), 4),
            "dist_mm_mean": round(float(np.mean([r["mean_min_dist_mm"] for r in runs])), 2),
            "iso_viol_mean": round(float(np.mean([r["iso_force_viol_pct"] for r in runs])), 2),
            "t4_iso_viol_mean": round(float(np.mean([r["t4_iso_viol_pct"] for r in runs])), 2),
            "per_seed": runs,
        }

    # Paired Wilcoxon tests (Top_Pareto > Best_Uniform across all 10 seeds)
    u_comb = np.array([r["combined_safe_success_pct"] for r in confirm["Best_Uniform_Baseline"]["per_seed"]])
    c_comb = np.array([r["combined_safe_success_pct"] for r in confirm["Top_Pareto_CoDesigned"]["per_seed"]])
    u_t4 = np.array([r["t4_adv_safe_success_pct"] for r in confirm["Best_Uniform_Baseline"]["per_seed"]])
    c_t4 = np.array([r["t4_adv_safe_success_pct"] for r in confirm["Top_Pareto_CoDesigned"]["per_seed"]])
    try:
        p_comb = float(stats.wilcoxon(c_comb, u_comb, alternative="greater").pvalue)
    except Exception:
        p_comb = 1.0
    try:
        p_t4 = float(stats.wilcoxon(c_t4, u_t4, alternative="greater").pvalue)
    except Exception:
        p_t4 = 1.0

    report = {
        "phase": "Phase_4_H3_NSGA2_48Trials_10Seed_v2.0",
        "elapsed_total_sec": round(time.perf_counter() - t0, 1),
        "n_trials": n_trials,
        "hypervolume_uniform_baselines": hv_base,
        "hypervolume_codesigned_pareto": hv_co,
        "hypervolume_gain_pct": hv_gain,
        "uniform_baselines": uniform_baselines,
        "pareto_optimal_morphologies": pareto_rows,
        "ten_seed_confirmation": confirm,
        "wilcoxon_10seed_paired": {
            "combined_safe_mean_gain_pct": round(float(np.mean(c_comb - u_comb)), 2),
            "combined_wins_of_10": int(np.sum(c_comb > u_comb)),
            "combined_wilcoxon_p": float(f"{p_comb:.4e}"),
            "t4_adv_mean_gain_pct": round(float(np.mean(c_t4 - u_t4)), 2),
            "t4_wins_of_10": int(np.sum(c_t4 > u_t4)),
            "t4_wilcoxon_p": float(f"{p_t4:.4e}"),
        },
    }
    rp = out_dir / "phase4_v2_48trials_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    hb.update("completed", "h3_done", metrics={"hv_gain_pct": hv_gain, "p_comb": p_comb})
    print("=" * 72)
    print(f"H3 PHASE 4 V2 COMPLETE ({report['elapsed_total_sec']}s) | HV +{hv_gain}% | 10-seed gain +{report['wilcoxon_10seed_paired']['combined_safe_mean_gain_pct']}% (p={p_comb:.4g})")
    print("=" * 72)
    return report


if __name__ == "__main__":
    run_phase4_v2(os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR"))
