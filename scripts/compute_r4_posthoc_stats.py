"""Deterministic post-hoc statistical verification script for Paper 05 v5.1.0.

Computes and archives ALL paired exact two-sided Wilcoxon signed-rank tests,
Holm-Bonferroni step-down adjustments, and cross-file number consistency checks
strictly from committed local JSON artifacts into `results/r4_3_posthoc_wilcoxon.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def two_sided_wilcoxon(a: List[float], b: List[float]) -> Dict[str, float | int]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        p_val = 1.0
    else:
        p_val = float(stats.wilcoxon(nz, alternative="two-sided", method="exact").pvalue)
    return {
        "n": int(len(xa)),
        "mean_a": round(float(np.mean(xa)), 2),
        "mean_b": round(float(np.mean(xb)), 2),
        "mean_diff_pp": round(float(np.mean(diff)), 2),
        "wins_a_over_b": int(np.sum(diff > 1e-12)),
        "losses_a_vs_b": int(np.sum(diff < -1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "wilcoxon_p_two_sided": float(f"{p_val:.6g}"),
    }


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = float(f"{running_max:.6g}")
    return adj


def main() -> None:
    r3 = json.loads((RES / "r3_forensic_fixes_report.json").read_text(encoding="utf-8"))
    r4 = json.loads((RES / "r4_v5_final_report.json").read_text(encoding="utf-8"))

    # 1. Phase 3 paired 10-seed comparisons across committed per-seed arrays (Seeds 42..902)
    b6_unshaped = r3["r3_4_boxclip_baseline_10seed"]["tasks"]
    b6_matched = r4["r4_3_fair_b6_and_matched_adaptive"]["B6_BoxClip_MatchedReward"]
    p0_adapt_m = r4["r4_3_fair_b6_and_matched_adaptive"]["P0_Adaptive_MatchedReward"]
    p0_ood10 = r3["r3_6_ood_10seed_and_n31_check"]["ood_10seed_P0_vs_B4Matched"]["regimes"]

    p3_wilcoxon = {}
    for task in (
        "T1_ConfinedBracing",
        "T2_WholeBodyObjectPush",
        "T3_FragileWallSliding",
        "T4_AdversarialRealTwin",
    ):
        b6_s = b6_unshaped[task]["per_seed_safe_pct"]
        b6m_s = b6_matched[task]["per_seed_safe_pct"]
        p0am_s = p0_adapt_m[task]["per_seed_safe_pct"]
        entry = {
            "B6_Unshaped_vs_B6_MatchedReward": two_sided_wilcoxon(b6_s, b6m_s),
            "P0_Adapt_Matched_vs_B6_MatchedReward": two_sided_wilcoxon(p0am_s, b6m_s),
        }
        if task == "T3_FragileWallSliding":
            p0_t3 = p0_ood10["Nominal_T3_rho100"]["P0_ResDR_rho124"]["per_seed"]
            entry["P0_10seed_vs_B6_Unshaped"] = two_sided_wilcoxon(p0_t3, b6_s)
            entry["P0_10seed_vs_B6_MatchedReward"] = two_sided_wilcoxon(p0_t3, b6m_s)
            entry["P0_Adapt_Matched_vs_P0_10seed"] = two_sided_wilcoxon(p0am_s, p0_t3)
        elif task == "T4_AdversarialRealTwin":
            p0_t4 = p0_ood10["DesignBound_T4_rho124"]["P0_ResDR_rho124"]["per_seed"]
            entry["P0_10seed_vs_B6_Unshaped"] = two_sided_wilcoxon(p0_t4, b6_s)
            entry["P0_10seed_vs_B6_MatchedReward"] = two_sided_wilcoxon(p0_t4, b6m_s)
            entry["P0_Adapt_Matched_vs_P0_10seed"] = two_sided_wilcoxon(p0am_s, p0_t4)
        p3_wilcoxon[task] = entry

    # 2. R4-4 10-seed retrained ablation violation-rate Wilcoxon (A0 vs A2/A3/A4)
    ab = r4["r4_4_retrained_ablations_10seed"]["variants"]
    a0_v = ab["A0_Full_KKT5_Passive_SSM"]["T4_per_seed_viol"]
    ab_viol_wilcoxon = {}
    p_viol_raw = {}
    for vk in ("A2_Cosine_NoKKT_Retrained", "A3_ActiveRetract_Retrained", "A4_NoDeadzoneSSM_Retrained"):
        res_v = two_sided_wilcoxon(ab[vk]["T4_per_seed_viol"], a0_v)
        ab_viol_wilcoxon[vk] = res_v
        p_viol_raw[vk] = res_v["wilcoxon_p_two_sided"]
    p_viol_holm = holm_bonferroni(p_viol_raw)
    for vk, ph in p_viol_holm.items():
        ab_viol_wilcoxon[vk]["T4_viol_p_holm"] = ph

    # 3. Table 6 7-way Holm-Bonferroni across all 7 non-uniform morphologies vs Uniform_Medium (Held-out Seeds 43-51)
    morphs = r3["r3_5_phase4_radius_aware_and_native"]["morphologies"]
    u9 = [r for r in morphs["Uniform_Medium"]["per_seed"] if r["seed"] != 42]
    u9_t4 = [r["t4_safe"] for r in u9]
    u9_ood = [r["ood_5p2N_safe"] for r in u9]

    p4_t4_raw, p4_ood_raw = {}, {}
    p4_detail = {}
    for mkey in (
        "Phase3_Default_Taper",
        "NSGA2_Trial_34_NominalPeak",
        "NSGA2_Trial_01_InvertedTaper",
        "NSGA2_Trial_05_MonotonicTaper",
        "NSGA2_Trial_12_MonotonicTaper24",
        "AdvNSGA2_Trial_01_ShockOpt",
    ):
        m9 = [r for r in morphs[mkey]["per_seed"] if r["seed"] != 42]
        w_t4 = two_sided_wilcoxon([r["t4_safe"] for r in m9], u9_t4)
        w_ood = two_sided_wilcoxon([r["ood_5p2N_safe"] for r in m9], u9_ood)
        p4_t4_raw[mkey] = w_t4["wilcoxon_p_two_sided"]
        p4_ood_raw[mkey] = w_ood["wilcoxon_p_two_sided"]
        p4_detail[mkey] = {"t4_vs_uniform": w_t4, "ood_vs_uniform": w_ood}

    rad9 = [r for r in r4["r4_6_radius_aware_adv_nsga2"]["best_trial_per_seed"] if r["seed"] != 42]
    w_rad_t4 = two_sided_wilcoxon([r["t4_safe"] for r in rad9], u9_t4)
    w_rad_ood = two_sided_wilcoxon([r["ood_5p2N_safe"] for r in rad9], u9_ood)
    p4_t4_raw["RadAwareAdvNSGA2_Trial_06"] = w_rad_t4["wilcoxon_p_two_sided"]
    p4_ood_raw["RadAwareAdvNSGA2_Trial_06"] = w_rad_ood["wilcoxon_p_two_sided"]
    p4_detail["RadAwareAdvNSGA2_Trial_06"] = {"t4_vs_uniform": w_rad_t4, "ood_vs_uniform": w_rad_ood}

    p4_t4_holm = holm_bonferroni(p4_t4_raw)
    p4_ood_holm = holm_bonferroni(p4_ood_raw)
    for k in p4_detail:
        p4_detail[k]["t4_p_holm_7way"] = p4_t4_holm[k]
        p4_detail[k]["t4_dir"] = "up" if p4_detail[k]["t4_vs_uniform"]["mean_diff_pp"] >= 0 else "down"
        p4_detail[k]["ood_p_holm_7way"] = p4_ood_holm[k]
        p4_detail[k]["ood_dir"] = "up" if p4_detail[k]["ood_vs_uniform"]["mean_diff_pp"] >= 0 else "down"

    # 4. Cross-check Phase 2 D1 FBG exact reduction M3 vs M2_Match
    fbg_m3 = r4["r4_2_phase2_pertrial_and_resdr_mapping"]["D1_curvature"]["M3_PI_ResTDCR"]["overall_rmse_mean"]
    fbg_m2m = r4["r4_2_phase2_pertrial_and_resdr_mapping"]["D1_curvature"]["M2_MatchedGRU"]["overall_rmse_mean"]
    fbg_red_pct = round(100.0 * (fbg_m2m - fbg_m3) / fbg_m2m, 2)

    out = {
        "module": "R4_PostHoc_Deterministic_Statistical_Audit_v5_1",
        "phase3_10seed_paired_wilcoxon": p3_wilcoxon,
        "r4_4_ablation_T4_violation_rate_wilcoxon_vs_A0": ab_viol_wilcoxon,
        "phase4_heldout9_7way_holm_vs_Uniform_Medium": p4_detail,
        "phase2_d1_fbg_m3_vs_m2match_check": {
            "m3_rmse": fbg_m3,
            "m2_match_rmse": fbg_m2m,
            "reduction_pct": fbg_red_pct,
        },
    }
    out_path = RES / "r4_3_posthoc_wilcoxon.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
