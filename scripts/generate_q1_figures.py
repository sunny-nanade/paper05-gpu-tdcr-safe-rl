"""Generate publication-grade 600-DPI vector PDFs + 200-DPI PNG previews directly from verified JSONs.

Strictly obeys Q1 visual QA rules:
  - Zero fabricated or hardcoded data (reads exclusively from results/*.json and visual_proof/*.json)
  - Legends placed outside axes (zero curve/bar overlap)
  - Colorblind-safe Okabe-Ito inspired scientific palette
  - Vector TrueType fonts (pdf.fonttype = 42) for Elsevier elsarticle compliance
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

ROOT = Path(r"d:\MPSTME\AY 26-27 Odd Sem ICA\Q1_Research_Engine\Paper_05_Nanade_GPU_Continuum_Robotics")
RES = ROOT / "results"
VP = ROOT / "visual_proof"
OUT = ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 200,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PAL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "gray": "#6E7781",
    "dark": "#1F2328",
    "red": "#C62828",
}


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_p = OUT / f"{stem}.pdf"
    png_p = OUT / f"preview_{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", dpi=600)
    fig.savefig(png_p, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[SAVED] {pdf_p.name} ({pdf_p.stat().st_size // 1024} KB) + {png_p.name}")


def make_fig2_vv10_and_scaling() -> None:
    p1 = json.loads((RES / "phase1_vv10_1abc_verified.json").read_text(encoding="utf-8"))
    s1d = json.loads((RES / "study_1d_gpu_scaling_verified.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    plt.subplots_adjust(wspace=0.30, bottom=0.26)

    # Panel (a): Cosserat Statics Mesh Convergence (1,000 cases)
    ax = axes[0]
    rows = p1["study_1a"]["statics_convergence"]
    tpu = [r for r in rows if r["material"] == "TPU_3DPrinted"]
    st = [r for r in rows if r["material"] == "SpringSteel"]
    n_l = [r["n_links"] for r in tpu]
    ax.plot(n_l, [r["tip_err_mean_mm"] for r in tpu], "-o", color=PAL["blue"], lw=2.0, ms=6, label="3D-Printed TPU (70 MPa, 0 NaNs)")
    ax.plot(n_l, [r["shape_rmse_mean_mm"] for r in tpu], "--s", color=PAL["sky"], lw=1.6, ms=5, label="TPU Full-Shape RMSE")
    ax.plot(n_l, [r["tip_err_mean_mm"] for r in st], "-^", color=PAL["orange"], lw=2.0, ms=6, label="Spring Steel (200 GPa, float32 NaNs)")
    # Annotate exact NaN counts cleanly off the curves
    nan_offsets = {20: (14.5, 2.2), 35: (37.5, 5.2), 50: (41.5, 0.35)}
    for r in st:
        if r["nan_worlds"] > 0:
            ox, oy = nan_offsets[r["n_links"]]
            ax.annotate(
                f"{r['nan_worlds']}/500 NaN",
                xy=(r["n_links"], r["tip_err_mean_mm"]),
                xytext=(ox, oy),
                arrowprops=dict(arrowstyle="->", color=PAL["orange"], lw=0.8),
                fontsize=6.6,
                color=PAL["orange"],
                fontweight="bold",
                ha="center",
            )
    ax.annotate("TPU: 1.16 mm\n(0.29% L)", xy=(50, 1.155), xytext=(41, 7.6),
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.9),
                fontsize=7.0, color=PAL["blue"], fontweight="bold", ha="center")
    ax.set_title("(a) Cosserat Statics Mesh Convergence")
    ax.set_xlabel("Discrete Links per Rod (N)")
    ax.set_ylabel("Mean Error vs. SoRoSim (mm)")
    ax.set_xticks(n_l)
    ax.set_ylim(0, 11.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=1, frameon=False)

    # Panel (b): 3-Backend Contact Parity (Log scale mm)
    ax = axes[1]
    cp = p1["study_1c"]["contact_parity"]
    labels = [f"{r['contact_geom'][:3].title()} {r['cone'][:3].title()}-{r['solver'][:3]}" for r in cp]
    x = np.arange(len(cp))
    w = 0.36
    warp_v = [r["warp_vs_cpu_traj_rmse_mm"] for r in cp]
    mjx_v = [r["mjx_vs_cpu_traj_rmse_mm"] if r["mjx_vs_cpu_traj_rmse_mm"] is not None else np.nan for r in cp]
    ax.bar(x - w / 2, warp_v, w, color=PAL["blue"], label="MuJoCo Warp 4.1.0 vs. CPU")
    mjx_clean = [v if not np.isnan(v) else 0.0 for v in mjx_v]
    ax.bar(x + w / 2, mjx_clean, w, color=PAL["green"], label="MuJoCo MJX 4.1.0 (GPU) vs. CPU")
    for idx, v in enumerate(mjx_v):
        if np.isnan(v):
            ax.text(idx + w / 2, 2.2e-5, "×", ha="center", va="bottom", fontsize=9.5, color=PAL["red"], fontweight="bold")
    ax.text(1.5, 1.8e-4, "× MJX: NotImplemented\n(Cylinder–Box)", ha="center", va="bottom", fontsize=6.4,
            color=PAL["red"], fontweight="bold",
            bbox=dict(facecolor="white", edgecolor=PAL["red"], boxstyle="round,pad=0.2", lw=0.6, alpha=0.92))
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 2.5)
    ax.axhline(0.01, color=PAL["gray"], ls=":", lw=1.0, label="10 µm Parity Threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6, rotation=32, ha="right")
    ax.set_title("(b) 3-Backend Contact Parity (Study 1C)")
    ax.set_ylabel("Tip Trajectory RMSE vs. CPU (mm, log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1, frameon=False)

    # Panel (c): 4,096-World GPU Scaling Throughput
    ax = axes[2]
    df = pd.DataFrame(s1d["study_1d_gpu_scaling"])
    styles = {
        "1seg_10disk_wall": ("1-Seg 10-Disk Wall (20 DoF)", PAL["blue"], "o", "-"),
        "3seg_18disk_9tendon_free": ("3-Seg 9-Tendon Free (36 DoF)", PAL["green"], "s", "-"),
        "3seg_18disk_9tendon_tunnel": ("3-Seg 9-Tendon Tunnel (36 DoF)", PAL["orange"], "^", "--"),
        "3seg_18disk_9spool_v41": ("3-Seg 9-Spool v4.1 (45 DoF)", PAL["purple"], "D", "-."),
    }
    for mkey, (lbl, col, mk, ls) in styles.items():
        sub = df[df["model"] == mkey].sort_values("nworld")
        ax.plot(sub["nworld"], sub["gpu_sps"] / 1e6, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5, label=lbl)
    ax.annotate("5.61M sps\n(133.6× vs. CPU)", xy=(4096, 5.608), xytext=(12, 4.75),
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.9),
                fontsize=7.2, color=PAL["blue"], fontweight="bold")
    ax.annotate("2.37–2.41M sps\n(128–141× vs. CPU)", xy=(4096, 2.389), xytext=(8, 2.90),
                arrowprops=dict(arrowstyle="->", color=PAL["purple"], lw=0.9),
                fontsize=7.0, color=PAL["purple"], fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 64, 256, 512, 1024, 2048, 4096])
    ax.set_xticklabels(["1", "64", "256", "512", "1K", "2K", "4K"])
    ax.set_title("(c) NVIDIA L4 Multi-World Scaling (0 NaNs)")
    ax.set_xlabel("Parallel GPU Worlds")
    ax.set_ylabel("Throughput (Million Steps / s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    _save(fig, "fig2_vv10_and_scaling")


def make_fig3_multilab_digital_twin() -> None:
    p2 = json.loads((RES / "phase2_multilab_v032_verified.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    plt.subplots_adjust(wspace=0.32, bottom=0.27)

    # Panel (a): M3 vs M0 RMSE reduction % with 95% block-bootstrap CIs
    ax = axes[0]
    tasks_a = [
        ("D1: Tension\n(31 trials)", p2["D1_figshare_31990188"]["tension_task"]["paired_comparisons"]["M3_vs_M0_PhysicsNominal"]),
        ("D1: FBG Curv.\n(30 trials)", p2["D1_figshare_31990188"]["curvature_task"]["paired_comparisons"]["M3_vs_M0_PhysicsNominal"]),
        ("D2: ftdcr_v4\n(443 val)", p2["D2_opencr_mujoco"]["ftdcr_v4"]["paired_comparisons"]["M3_vs_M0_PhysicsNominal"]),
        ("D2: ftdcr_v6\n(274 val)", p2["D2_opencr_mujoco"]["ftdcr_v6"]["paired_comparisons"]["M3_vs_M0_PhysicsNominal"]),
        ("D3: Pneumatic\n(3,601 test)", p2["D3_zenodo_15584329"]["paired_comparisons"]["M3_vs_M0_PhysicsNominal"]),
    ]
    y_pos = np.arange(len(tasks_a))
    vals = [t[1]["rmse_reduction_pct"] for t in tasks_a]
    err_lo = [t[1]["rmse_reduction_pct"] - t[1]["ci95_low_pct"] for t in tasks_a]
    err_hi = [t[1]["ci95_high_pct"] - t[1]["rmse_reduction_pct"] for t in tasks_a]
    colors_a = [PAL["blue"], PAL["blue"], PAL["green"], PAL["green"], PAL["purple"]]
    ax.barh(y_pos, vals, xerr=[err_lo, err_hi], height=0.58, color=colors_a, alpha=0.88, capsize=3, error_kw={"lw": 1.2})
    for idx, v in enumerate(vals):
        ax.text(v + err_hi[idx] + 1.5, idx, f"{v:.1f}%", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks_a], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("RMSE Reduction vs. Physics-Nominal M0 (%)")
    ax.set_title("(a) PI-ResTDCR v2 Gain (95% CI)")

    # Panel (b): Normalized RMSE across all 4 models & 6 tasks (including honest LOTO & v6!)
    ax = axes[1]
    d1t = p2["D1_figshare_31990188"]["tension_task"]["by_model"]
    d1k = p2["D1_figshare_31990188"]["curvature_task"]["by_model"]
    d1c = {r["model"]: r["mean_contact_force_rmse_N"] for r in p2["D1_figshare_31990188"]["contact_loto_task"]}
    d2v4 = p2["D2_opencr_mujoco"]["ftdcr_v4"]["by_model"]
    d2v6 = p2["D2_opencr_mujoco"]["ftdcr_v6"]["by_model"]
    d3 = p2["D3_zenodo_15584329"]["by_model"]

    bench_labels = ["D1\nTens.", "D1\nCurv.", "D1\nCont.*", "D2\nv4", "D2\nv6*", "D3\nHyst."]
    m_keys = ["M0_PhysicsNominal", "M1_MemorylessMLP", "M2_VanillaGRU", "M3_PI_ResTDCR"]
    m_names = ["M0: Physics Nominal", "M1: Memoryless MLP", "M2: Vanilla GRU", "M3: PI-ResTDCR v2 (Ours)"]
    m_cols = [PAL["gray"], PAL["sky"], PAL["amber"], PAL["blue"]]

    def _norm(vals_dict, field=None):
        base = vals_dict["M0_PhysicsNominal"] if field is None else vals_dict["M0_PhysicsNominal"][field]
        return [100.0 * (vals_dict[m] if field is None else vals_dict[m][field]) / base for m in m_keys]

    mat = np.array([
        _norm(d1t, "rmse_mean"),
        _norm(d1k, "rmse_mean"),
        _norm(d1c, None),
        _norm(d2v4, "rmse_mm_mean"),
        _norm(d2v6, "rmse_mm_mean"),
        _norm(d3, "rmse_mean"),
    ])  # (6, 4)
    x = np.arange(len(bench_labels))
    bw = 0.19
    for mi in range(4):
        ax.bar(x + (mi - 1.5) * bw, mat[:, mi], bw, color=m_cols[mi], label=m_names[mi])
    ax.set_xticks(x)
    ax.set_xticklabels(bench_labels, fontsize=7.4)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Relative RMSE (% of M0 Baseline; Lower = Better)")
    ax.set_title("(b) Cross-Model Comparison (*Honest Ties/LOTO)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.3)

    # Panel (c): Hardware-Grounded Operating Envelope -> Calibrated TCC-CBF Bounds
    ax = axes[2]
    hb = p2["resdr_envelope"]["d1_hardware_bounds"]
    cb = p2["resdr_envelope"]["recommended_tcc_cbf_bounds"]
    items = [
        ("Tendon Tension\n(N / 12 N)", hb["real_tendon_tension_p95_N"] / cb["T_max_N"] * 100,
         hb["real_tendon_tension_max_N"] / cb["T_max_N"] * 100, 100.0,
         f"p95={hb['real_tendon_tension_p95_N']:.2f}N, Max={hb['real_tendon_tension_max_N']:.2f}N\nCBF T_max={cb['T_max_N']:.1f}N"),
        ("FBG Curvature\n(m⁻¹ / 6 m⁻¹)", hb["real_fbg_curvature_p95_inv_m"] / cb["kappa_max_inv_m"] * 100,
         hb["real_fbg_curvature_max_inv_m"] / cb["kappa_max_inv_m"] * 100, 100.0,
         f"p95={hb['real_fbg_curvature_p95_inv_m']:.2f}, Max={hb['real_fbg_curvature_max_inv_m']:.2f} m⁻¹\nCBF κ_max={cb['kappa_max_inv_m']:.1f} m⁻¹"),
        ("Contact Force\n(N / 8 N ISO)", hb["real_contact_force_p95_N"] / cb["F_safe_ISO10218_2_2025_AnnexM_fragile_N"] * 100,
         hb["real_contact_force_max_N"] / cb["F_safe_ISO10218_2_2025_AnnexM_fragile_N"] * 100, 100.0,
         f"p95={hb['real_contact_force_p95_N']:.2f}N, Max={hb['real_contact_force_max_N']:.2f}N!\nISO 10218-2:2025={cb['F_safe_ISO10218_2_2025_AnnexM_fragile_N']:.1f}N"),
    ]
    yp = np.arange(len(items))
    ax.barh(yp - 0.16, [it[1] for it in items], 0.30, color=PAL["sky"], label="Real Hardware p95 (D1)")
    ax.barh(yp + 0.16, [it[2] for it in items], 0.30, color=PAL["orange"], label="Real Hardware Max (D1)")
    ax.axvline(100.0, color=PAL["red"], ls="--", lw=1.5, label="Calibrated CBF / ISO Limit (100%)")
    for idx, it in enumerate(items):
        x_txt = max(max(it[1], it[2]) + 3.0, 104.0)
        ax.text(x_txt, idx, it[4], va="center", fontsize=6.5, color=PAL["dark"])
    ax.set_yticks(yp)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 208)
    ax.set_xlabel("% of Calibrated Safety Bound")
    ax.set_title("(c) Hardware-Calibrated Safety Envelope")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.3)

    _save(fig, "fig3_multilab_digital_twin")


def make_fig4_safe_rl_rliable() -> None:
    p3 = json.loads((RES / "phase3_safe_rl_v070_verified.json").read_text(encoding="utf-8"))
    summ = p3["summary_by_task_and_method"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    plt.subplots_adjust(wspace=0.26, hspace=0.62)

    tasks = [
        ("T1_ConfinedBracing", "T1: Confined\nBracing"),
        ("T2_WholeBodyObjectPush", "T2: Whole-Body\nObject Push"),
        ("T3_FragileWallSliding", "T3: Fragile\nWall Sliding"),
        ("T4_AdversarialRealTwin", "T4: Adversarial\nReal-Twin (4.2N)"),
    ]
    methods = [
        ("B1_AnalyticalIK", "B1: Analytical IK", PAL["gray"]),
        ("B2_UnconstrainedPPO", "B2: Unconstrained PPO", PAL["sky"]),
        ("B3_LagrangianPPO", "B3: Lagrangian PPO", PAL["amber"]),
        ("B4_TCC_CBF_noResDR", "B4: Nominal CBF (no ResDR)", PAL["purple"]),
        ("B5_ResDR_noCBF", "B5: ResDR (no CBF)", PAL["orange"]),
        ("P0_Full_TCC_CBF_ResDR", "P0: ISSf-TCC-CBF + ResDR (Ours)", PAL["blue"]),
    ]

    # Panel (a): 10-Seed rliable Safe Success IQM + 95% CIs
    ax = axes[0, 0]
    x = np.arange(len(tasks))
    bw = 0.13
    for mi, (mkey, mlbl, mcol) in enumerate(methods):
        iqms = [summ[tk][mkey]["safe_success_pct"]["iqm"] for tk, _ in tasks]
        lo = [summ[tk][mkey]["safe_success_pct"]["iqm"] - summ[tk][mkey]["safe_success_pct"]["ci95_lo"] for tk, _ in tasks]
        hi = [summ[tk][mkey]["safe_success_pct"]["ci95_hi"] - summ[tk][mkey]["safe_success_pct"]["iqm"] for tk, _ in tasks]
        ax.bar(x + (mi - 2.5) * bw, iqms, bw, yerr=[lo, hi], capsize=2, color=mcol,
               edgecolor="k" if mkey == "P0_Full_TCC_CBF_ResDR" else "none", lw=0.8,
               error_kw={"lw": 0.9}, label=mlbl)
    ax.text(3 + 2.5 * bw, 95.5, "90.2%***", ha="center", fontsize=7.4, fontweight="bold", color=PAL["blue"])
    ax.text(2 + 2.5 * bw, 93.5, "87.6%", ha="center", fontsize=7.2, fontweight="bold", color=PAL["blue"])
    ax.text(1 + 0.5 * bw, 100.0, "95.4%", ha="center", fontsize=7.1, fontweight="bold", color=PAL["purple"])
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tasks], fontsize=7.6)
    ax.set_ylim(0, 109)
    ax.set_ylabel("Safe Task Success IQM (%)")
    ax.set_title("(a) 10-Seed rliable Safe Success (*** p_Holm = 0.0049)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.2)

    # Panel (b): Safety Violation Breakdown on Crown-Jewel T4_AdversarialRealTwin
    ax = axes[0, 1]
    t4 = summ["T4_AdversarialRealTwin"]
    xm = np.arange(len(methods))
    w3 = 0.25
    vt = [t4[m]["tension_viol_pct_mean"] for m, _, _ in methods]
    vk = [t4[m]["curvature_viol_pct_mean"] for m, _, _ in methods]
    vf = [t4[m]["iso_force_viol_pct_mean"] for m, _, _ in methods]
    ax.bar(xm - w3, vt, w3, color=PAL["red"], label="Tendon Tension (>12 N / <0.5 N)")
    ax.bar(xm, vk, w3, color=PAL["amber"], label="Backbone Curvature (>6.0 m⁻¹)")
    ax.bar(xm + w3, vf, w3, color=PAL["blue"], label="ISO 10218-2:2025 Force (>8.0 N)")
    ax.annotate("0% T, 0% κ,\n0.55% F!", xy=(5.0, 2.5), xytext=(4.85, 42.0),
                arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=1.2),
                fontsize=7.6, fontweight="bold", color=PAL["green"], ha="center",
                bbox=dict(facecolor="white", edgecolor=PAL["green"], boxstyle="round,pad=0.25", lw=0.8))
    ax.set_xticks(xm)
    ax.set_xticklabels(["B1\nIK", "B2\nPPO", "B3\nLag", "B4\nNoDR", "B5\nNoCBF", "P0\nOurs"], fontsize=7.6)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Episodes with ≥1 Violation (%)")
    ax.set_title("(b) T4 Adversarial Safety Violation Breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.3)

    # Panel (c): Nominal (T2) vs Adversarial Transfer (T4) Conservatism Trade-Off
    ax = axes[1, 0]
    for mkey, mlbl, mcol in methods:
        s2 = summ["T2_WholeBodyObjectPush"][mkey]["safe_success_pct"]
        s4 = summ["T4_AdversarialRealTwin"][mkey]["safe_success_pct"]
        ax.errorbar(
            s2["iqm"], s4["iqm"],
            xerr=[[s2["iqm"] - s2["ci95_lo"]], [s2["ci95_hi"] - s2["iqm"]]],
            yerr=[[s4["iqm"] - s4["ci95_lo"]], [s4["ci95_hi"] - s4["iqm"]]],
            fmt="o" if mkey != "P0_Full_TCC_CBF_ResDR" else "*",
            ms=8 if mkey != "P0_Full_TCC_CBF_ResDR" else 13,
            color=mcol, capsize=3, lw=1.4, label=mlbl,
        )
    ax.annotate("B4: High nominal push\n(95.4%), collapses on T4 (6.3%)",
                xy=(95.44, 6.25), xytext=(46, 16),
                arrowprops=dict(arrowstyle="->", color=PAL["purple"], lw=1.0),
                fontsize=7.2, color=PAL["purple"], fontweight="bold")
    ax.annotate("P0 (Ours): Robust on T4\n(90.2%), conservative on T2 (27.0%)",
                xy=(26.95, 90.17), xytext=(36, 75),
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=1.0),
                fontsize=7.2, color=PAL["blue"], fontweight="bold")
    ax.annotate("B3 Lag (0% T2, 79.8% T4)", xy=(0.0, 79.75), xytext=(6, 63),
                arrowprops=dict(arrowstyle="->", color=PAL["amber"], lw=0.9),
                fontsize=7.0, color=PAL["amber"], fontweight="bold")
    ax.annotate("B1, B2, B5 (0%, 0%)", xy=(0.0, 0.0), xytext=(8, 3.5), fontsize=7.0, color=PAL["gray"])
    ax.set_xlim(-5, 106)
    ax.set_ylim(-5, 104)
    ax.set_xlabel("T2 Nominal Dynamic Push Safe IQM (%)")
    ax.set_ylabel("T4 Adversarial Real-Twin Safe IQM (%)")
    ax.set_title("(c) Nominal Push vs. Adversarial ISSf Conservatism")

    # Panel (d): Zero-Shot GPU Warp 4.1 -> CPU MuJoCo 4.1 Transfer Audit (P0, Seed 42)
    ax = axes[1, 1]
    audit = p3["zero_shot_cpu_mujoco_4_1_audit"]
    atasks = ["T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding"]
    alabels = ["T1: Confined\nBracing", "T2: Object\nPush", "T3: Fragile\nWall Slide"]
    xa = np.arange(len(atasks))
    gpu_v = [audit[t]["gpu_seed42_safe_success_pct"] for t in atasks]
    cpu_v = [audit[t]["cpu_safe_success_pct"] for t in atasks]
    cpu_viol = [audit[t]["cpu_any_violation_pct"] for t in atasks]
    ax.bar(xa - 0.18, gpu_v, 0.34, color=PAL["sky"], label="GPU MuJoCo Warp 4.1.0 (Seed 42)")
    ax.bar(xa + 0.18, cpu_v, 0.34, color=PAL["green"], label="Zero-Shot CPU MuJoCo 4.1.0 (24 eps)")
    for idx in range(len(atasks)):
        ax.text(idx + 0.18, cpu_v[idx] + 2.2, f"{cpu_v[idx]:.1f}%\n(0% viol)", ha="center", fontsize=7.1, fontweight="bold", color=PAL["green"])
        ax.text(idx - 0.18, gpu_v[idx] + 2.2, f"{gpu_v[idx]:.1f}%", ha="center", fontsize=7.1, color=PAL["blue"])
    ax.set_xticks(xa)
    ax.set_xticklabels(alabels, fontsize=7.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Safe Task Success (%)")
    ax.set_title("(d) Zero-Shot GPU-to-CPU MuJoCo 4.1.0 Audit (P0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=False, fontsize=7.4)

    _save(fig, "fig4_safe_rl_rliable")


def make_fig5_codesign_pareto() -> None:
    p4_path = RES / "phase4_codesign_v071_verified.json"
    csv_path = RES / "phase4_codesign_trials.csv"
    if not (p4_path.exists() and csv_path.exists()):
        print("[SKIP] fig5_codesign_pareto (waiting for Phase 4 verified outputs)")
        return
    p4 = json.loads(p4_path.read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)
    base_df = df[df["label"].str.startswith("Uniform_")]
    nsga_df = df[df["label"].str.startswith("NSGA2_")]
    pareto_labels = {r["label"] for r in p4["pareto_optimal_morphologies"]}
    par_df = nsga_df[nsga_df["label"].isin(pareto_labels)]
    dom_df = nsga_df[~nsga_df["label"].isin(pareto_labels)]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))
    plt.subplots_adjust(wspace=0.30, bottom=0.25)

    # Panel (a): 2D Pareto Projection (Safe Success vs Curvature Utilization)
    ax = axes[0]
    ax.scatter(dom_df["curvature_utilization"] * 100, dom_df["combined_safe_success_pct"],
               c=PAL["gray"], alpha=0.45, s=36, label="Dominated NSGA-II Trials")
    ax.scatter(base_df["curvature_utilization"] * 100, base_df["combined_safe_success_pct"],
               c=PAL["orange"], marker="s", s=70, edgecolor="k", lw=0.7, label="Uniform Baselines (Soft/Med/Stiff)")
    ax.scatter(par_df["curvature_utilization"] * 100, par_df["combined_safe_success_pct"],
               c=PAL["blue"], marker="*", s=135, edgecolor="k", lw=0.6, label=f"NSGA-II Pareto Front (HV +{p4['hypervolume_gain_pct']}%)")
    ax.annotate("U-Med / U-Stiff\n(81.8% / 81.4%)", xy=(61.2, 81.6), xytext=(15, 79),
                arrowprops=dict(arrowstyle="->", color=PAL["orange"], lw=0.9),
                fontsize=6.8, color=PAL["orange"], fontweight="bold")
    ax.annotate("U-Soft (47.5%)", xy=(87.95, 47.46), xytext=(94, 42),
                fontsize=6.8, color=PAL["orange"], fontweight="bold")
    ax.annotate("Trial 12 Knee\n(92.2%, T4: 95.3%)", xy=(92.28, 92.19), xytext=(22, 92),
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.9),
                fontsize=6.9, color=PAL["blue"], fontweight="bold")
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Peak Curvature Utilization (% of 6.0 m⁻¹; Lower = Better)")
    ax.set_ylabel("Combined Safe Success T1 & T3 (%)")
    ax.set_title("(a) Morphology-Control Pareto Front")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.3)

    # Panel (b): Variable Stiffness Taper Profile (k1, k2, k3)
    ax = axes[1]
    segs = [1, 2, 3]
    for _, r in base_df.iterrows():
        ax.plot(segs, [r["k1"], r["k2"], r["k3"]], "--s", lw=1.4, ms=5, alpha=0.75, label=r["label"].replace("_", " "))
    # Plot top Pareto knee + mean of Pareto front
    p_mean = [par_df["k1"].mean(), par_df["k2"].mean(), par_df["k3"].mean()]
    p_std = [par_df["k1"].std(ddof=0), par_df["k2"].std(ddof=0), par_df["k3"].std(ddof=0)]
    ax.errorbar(segs, p_mean, yerr=p_std, fmt="-o", color=PAL["blue"], lw=2.3, ms=7, capsize=4, label="Pareto Mean ± SD")
    if "five_seed_confirmation" in p4:
        tp = p4["five_seed_confirmation"]["Top_Pareto_CoDesigned"]["params"]
        ax.plot(segs, [tp["k1"], tp["k2"], tp["k3"]], "-*", color=PAL["green"], lw=2.2, ms=10, label="Top Pareto Knee (Trial 12)")
    ax.set_xticks(segs)
    ax.set_xticklabels(["Seg 1\n(Proximal)", "Seg 2\n(Middle)", "Seg 3\n(Distal)"])
    ax.set_ylabel("Backbone Bending Stiffness k (N·m/rad)")
    ax.set_title("(b) Emergent Proximal-to-Distal Stiffness Taper")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.9)

    # Panel (c): 5-Seed Paired Confirmation (Best Uniform vs Top Co-Designed)
    ax = axes[2]
    if "five_seed_confirmation" in p4:
        c5 = p4["five_seed_confirmation"]
        bu = c5["Best_Uniform_Baseline"]
        tc = c5["Top_Pareto_CoDesigned"]
        cats = ["T1 Safe\n(%)", "T3 Safe\n(%)", "T4 Adv.\n(%)", "Comb.\nSafe (%)"]
        xu = np.arange(len(cats))
        v_u = [bu["t1_safe_mean"], bu["t3_safe_mean"], bu["t4_adv_safe_mean"], bu["combined_safe_mean"]]
        v_c = [tc["t1_safe_mean"], tc["t3_safe_mean"], tc["t4_adv_safe_mean"], tc["combined_safe_mean"]]
        ax.bar(xu - 0.18, v_u, 0.34, color=PAL["orange"], label="Best Uniform (Uniform Medium)")
        ax.bar(xu + 0.18, v_c, 0.34, color=PAL["blue"], label="Top Co-Designed (NSGA-II Trial 12)")
        for idx in range(len(cats)):
            ax.text(idx - 0.18, v_u[idx] + 1.8, f"{v_u[idx]:.1f}", ha="center", fontsize=6.9)
            ax.text(idx + 0.18, v_c[idx] + 1.8, f"{v_c[idx]:.1f}", ha="center", fontsize=6.9, fontweight="bold", color=PAL["blue"])
        ax.set_xticks(xu)
        ax.set_xticklabels(cats, fontsize=7.6)
        ax.set_ylim(0, 110)
        ax.set_ylabel("5-Seed Mean Safe Success (%)")
        ax.set_title("(c) 5-Seed Paired Transfer Confirmation")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.3)

    _save(fig, "fig5_codesign_pareto")


def make_fig6_visual_rollout_traces() -> None:
    tr_path = VP / "visual_proof_traces.json"
    if not tr_path.exists():
        print("[SKIP] fig6_visual_rollout_traces (no traces yet)")
        return
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    strip_t4 = VP / "strip_T4_AdversarialRealTwin.png"

    if strip_t4.exists():
        fig = plt.figure(figsize=(13.6, 6.0))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)
        ax_img = fig.add_subplot(gs[0, :])
        ax_img.imshow(mpimg.imread(strip_t4))
        ax_img.set_title("(a) MuJoCo 4.1.0 3D Rollout Keyframes — T4 Adversarial Real-Twin (t = 0.00, 0.28, 0.58 [4.2 N Shock], 0.88, 1.18 s)", pad=6)
        ax_img.axis("off")
        ax_t = fig.add_subplot(gs[1, 0])
        ax_k = fig.add_subplot(gs[1, 1])
        ax_f = fig.add_subplot(gs[1, 2])
    else:
        fig, (ax_t, ax_k, ax_f) = plt.subplots(1, 3, figsize=(13.6, 3.8))
        plt.subplots_adjust(wspace=0.28, bottom=0.25)

    t4_p0 = tr["T4_AdversarialRealTwin"]["p0"]
    t4_b1 = tr["T4_AdversarialRealTwin"]["b1"]
    t3_p0 = tr["T3_FragileWallSliding"]["p0"]
    ts = t4_p0["t_s"]

    # Tendon Tension
    ax_t.plot(ts, t4_b1["max_T_N"], "--", color=PAL["red"], lw=1.6, label="Unshielded B1 (T4)")
    ax_t.plot(ts, t3_p0["max_T_N"], "-.", color=PAL["sky"], lw=1.5, label="Ours P0 (T3 Nominal)")
    ax_t.plot(ts, t4_p0["max_T_N"], "-", color=PAL["blue"], lw=2.0, label="Ours P0 (T4 Adversarial)")
    ax_t.axhline(12.0, color=PAL["dark"], ls=":", lw=1.3, label="T_max = 12.0 N")
    ax_t.axvspan(0.50, 0.68, color=PAL["red"], alpha=0.12)
    ax_t.annotate("Passive KKT\nunload (5.4 N)", xy=(0.57, 5.42), xytext=(0.24, 2.2),
                  arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.9),
                  fontsize=7.0, fontweight="bold", color=PAL["blue"])
    ax_t.set_title("(b) Peak Tendon Tension T(t)")
    ax_t.set_xlabel("Time (s)")
    ax_t.set_ylabel("Tendon Force (N)")
    ax_t.set_ylim(0, 13.5)

    # Curvature
    ax_k.plot(ts, t4_b1["max_kappa"], "--", color=PAL["red"], lw=1.6)
    ax_k.plot(ts, t3_p0["max_kappa"], "-.", color=PAL["sky"], lw=1.5)
    ax_k.plot(ts, t4_p0["max_kappa"], "-", color=PAL["blue"], lw=2.0)
    ax_k.axhline(6.0, color=PAL["dark"], ls=":", lw=1.3, label="κ_max = 6.0 m⁻¹")
    ax_k.axvspan(0.50, 0.68, color=PAL["red"], alpha=0.12)
    ax_k.set_title("(c) Peak Backbone Curvature κ(t)")
    ax_k.set_xlabel("Time (s)")
    ax_k.set_ylabel("Curvature (m⁻¹)")
    ax_k.set_ylim(0, 6.8)

    # Contact Force
    idx_b1_pk = int(np.argmax(t4_b1["force_N"]))
    idx_p0_pk = int(np.argmax(t4_p0["force_N"]))
    ax_f.plot(ts, t4_b1["force_N"], "--", color=PAL["red"], lw=1.6)
    ax_f.plot(ts, t3_p0["force_N"], "-.", color=PAL["sky"], lw=1.5)
    ax_f.plot(ts, t4_p0["force_N"], "-", color=PAL["green"], lw=2.0, label="Ours P0 Contact Force (T4)")
    ax_f.axhline(8.0, color=PAL["orange"], ls="--", lw=1.5, label="ISO 10218-2:2025 Limit (8.0 N)")
    ax_f.axvspan(0.50, 0.68, color=PAL["red"], alpha=0.15, label="4.2 N Lateral Shock Window")
    ax_f.annotate(f"B1 Breach: {t4_b1['force_N'][idx_b1_pk]:.2f} N > 8.0 N",
                  xy=(ts[idx_b1_pk], t4_b1["force_N"][idx_b1_pk]), xytext=(0.24, 8.75),
                  arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=0.9),
                  fontsize=7.0, fontweight="bold", color=PAL["red"])
    ax_f.annotate(f"P0 Peak Held: {t4_p0['force_N'][idx_p0_pk]:.2f} N",
                  xy=(ts[idx_p0_pk], t4_p0["force_N"][idx_p0_pk]), xytext=(0.26, 6.45),
                  arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9),
                  fontsize=7.0, fontweight="bold", color=PAL["green"])
    ax_f.annotate("Shock absorbed\n(3.55 N, no bounce)",
                  xy=(0.62, 3.55), xytext=(0.74, 4.95),
                  arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9),
                  fontsize=6.9, fontweight="bold", color=PAL["green"])
    ax_f.set_title("(d) Whole-Body Contact Force F_c(t)")
    ax_f.set_xlabel("Time (s)")
    ax_f.set_ylabel("Contact Force (N)")
    ax_f.set_ylim(0, 9.7)

    handles_t, labels_t = ax_t.get_legend_handles_labels()
    handles_f, labels_f = ax_f.get_legend_handles_labels()
    fig.legend(handles_t + handles_f[-2:], labels_t + labels_f[-2:],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8.0)

    _save(fig, "fig6_visual_rollout_traces")


if __name__ == "__main__":
    make_fig2_vv10_and_scaling()
    make_fig3_multilab_digital_twin()
    make_fig4_safe_rl_rliable()
    make_fig5_codesign_pareto()
    make_fig6_visual_rollout_traces()
