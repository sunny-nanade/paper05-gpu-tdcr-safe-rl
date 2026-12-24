# Paper 05: GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1

**Manuscript:** *GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1: Cross-Backend Physics Verification, Hardware-Calibrated Residual Hysteresis Digital Twins, and Safety-Filtered Whole-Body Contact-Rich Reinforcement Learning*  
**Author:** Dr. Sunny Nanade (`sunny.nanade@nmims.edu`, ORCID `0000-0001-7098-1084`), Department of Mechanical Engineering, MPSTME, SVKM's NMIMS, Mumbai, India  
**Target Venue:** *Robotics and Autonomous Systems* (Elsevier, Traditional Subscription Track)

---

## Verified Experimental Artifacts (`v5.1.1-submission-ready`)

| Module | Primary Verified Artifacts | Key Verified Outcomes |
| :--- | :--- | :--- |
| **Phase 0 (Backend Gate)** | `results/phase0_gate_report.json` | Upgrading MuJoCo `3.11.0 -> 4.1.0` cuts baseline CPU-vs-Warp spatial-tendon tip drift >4,000x (`1.1044 -> 0.0002 mm`, joint drift `< 1e-6 rad`). |
| **Phase 1 (ASME V&V 10)** | `results/phase1_vv10_1abc_verified.json`, `results/phase1_polish_v032_verified.json`, `results/study_1d_gpu_scaling_verified.json`, `results/r3_forensic_fixes_report.json`, `results/r4_v5_final_report.json` | 3D-printed TPU (70 MPa): `1.155 mm` tip error (`0.289% L`), `0.590 mm` base-anchored shape RMSE (`0.147% L`), `0/2,000` NaNs; 200 GPa steel diverges in `float32` even at `dt = 0.25 ms`. `capsule+elliptic` reaches `20 nm` CPU-Warp parity (`0.00223 mm` MJX); MJX 4.1.0 lacks `(cylinder, box)`; `sphere_clean` spikes to `1e15 N`. Active-contact 4,096W throughput on 1x NVIDIA L4: `1.38-3.57M` steps/s (`117-121x` 1T CPU, `16.5-19.8x` 12-vCPU `mujoco.rollout`; `2.51-2.58M` unloaded). Self-contact GPU Warp divergence boundary documented explicitly. |
| **Phase 2 (Multi-Lab Digital Twin)** | `results/phase2_multilab_v032_verified.json`, `results/h1_real_vs_twin_waveforms.json`, `results/r3_forensic_fixes_report.json`, `results/r4_v5_final_report.json` | `PI-ResTDCR v2` (`129k-144k` params) vs. exact closed-form Ridge/OLS (`M0_OLS`) and a larger loss-matched 2-layer GRU (`M2_Match`, `167k-171k` params) across 3 physical labs: D1 tension `0.9629 N` (`-34.82%` vs OLS, `-9.38%` vs `M2_Match`, 3/4 trials, 3/3 seeds; OLS slightly edges learned models on `circle_fast`); D1 FBG `0.1064 m^-1` (`-5.7%` vs `M2_Match`, parity w/ MLP); D3 pneumatic `0.00012` (`-84.55%` vs OLS, `-77.98%` vs `M2_Match`, 3/3 seeds, residual hysteresis inset). Quasi-static D2 `ftdcr_v6` and 5-fold D1 contact LOTO reported transparently. Bouc-Wen vs. GRU decomposition documented. |
| **Phase 3 (Safe RL & Controls)** | `results/phase3_safe_rl_v070_verified.json`, `results/h2_contact_ablation_adaptive_report.json`, `results/r2_part1_safety_and_dt_report.json`, `results/r3_forensic_fixes_report.json`, `results/r4_v5_final_report.json`, `results/r4_3_posthoc_wilcoxon.json` | 400 isolated 10-seed `rliable` runs across `T1-T4`. On `T4` (worst-case ResDR + `4.49 N` shock), `P0` reaches `90.17%` safe IQM (`0.0%` T, `0.0%` kappa, `0.55%` F; 1-sided `p_Holm = 0.0049` vs `B1-B5`), beating reward-matched box+slew clip `B6-M` (`0.00%` on `T3`/`T4`, `p_two = 0.0020`, `100%` kappa, `63.9-80.0%` F breaches). Reward-matched `P0_Adapt-M` isolates `+17.84 pp` on `T2` (`44.79%`), restores `T1` (`81.12%`), and holds `89.97%` on `T4`. 10-seed retrained ablations confirm passivity (`A3`, `p_Holm = 0.0059`, `72x` higher viol.) and deadzone SSM (`A4`, `p_Holm = 0.0430`, `78x` higher viol.). Paired 720-ep GPU-CPU audit hits `100.0%` agreement (`mean |delta d| <= 0.18 mm`, max `3.06 mm`); 2,400 CPU episodes verify `0/240` native `mj_contactForce` + post-step kappa breaches (95% CI `[0.00, 1.53]%`); `dt = 1 ms` vs `2 ms` invariance verified (`94.06%` vs `94.06%`). |
| **Phase 4 (Radius-Aware Co-Design)** | `results/r2_part2_codesign_report.json`, `results/r3_forensic_fixes_report.json`, `results/r4_v5_final_report.json`, `results/r4_6_radaware_adv_nsga2_24trials.csv`, `results/r4_3_posthoc_wilcoxon.json` | Non-degenerate 3D Pareto HV (`comb >= 20%`): Uniform `0.5365` -> Equal-Budget Random-48 `0.7182` (`+33.87%`) -> `NSGA-II-48` `0.7291` (`+35.90%` vs uniform, `+1.51%` vs Random-48). Strictly held-out 9-seed radius-aware audits (Seeds 43-51) across 8 morphologies: 6 of 7 variable-stiffness designs reach `86.8-92.0%` `T4` (`Phase3_Default_Taper`: `92.03%`, `p_Holm = 0.0273`; geometry-exact 2-gen `RadAware_Trial_06`: `91.33%`). 3-seed 720-ep native CPU audits verify `0/720` native force breaches for tapered designs vs `116/720` proxy-loop (`133/720` native-loop) breaches on `Uniform_Medium` (co-varying proximal damping noted). Severe `5.56 N` OOD distal-length boundary and `0.00%` cross-axis `+Y` shock failure documented explicitly. |
| **Supplementary Video 1** | `visual_proof_v2/video_{T1,T2,T3,T4}_v2.mp4`, `visual_proof_v2/video_Phase4_Uniform_vs_CoDesigned.mp4` | Five unobstructed side-by-side 3D MuJoCo 4.1.0 H.264 rollouts contrasting `B2_UnconstrainedPPO` vs `P0_Adaptive` with real-time native `mj_contactForce` HUD. |
| **Manuscript & Gates** | `manuscript/main.pdf`, `manuscript/main_Overleaf_Ready.zip`, `manuscript/bib_audit_report.json`, `manuscript/latex_build_audit.json`, `manuscript/claims_audit_ledger.csv` | `71/71` references verified (`0` errors, `0` retractions); clean 27-page Elsevier two-column PDF (`0` undefined refs/citations, `0` BibTeX warnings, `0` overfull hboxes > 8 pt; 8 vector/TikZ figures, 7 tables). |

---

## Repository Structure

```text
Paper_05_Nanade_GPU_Continuum_Robotics/
|-- src/                     # Core MuJoCo 4.1 / Warp physics, PI-ResTDCR v2, KKT-CBF safe RL, and co-design scripts
|-- scripts/                 # Publication figure generator (generate_q1_figures.py) and post-hoc Wilcoxon audit script
|-- results/                 # Raw verified JSON/CSV experimental outputs (Phases 0-4 + forensic audits)
|-- visual_proof_v2/         # Five 3D MuJoCo 4.1.0 MP4 verification videos (Supplementary Video 1) + traces
|-- manuscript/              # LaTeX source (main.tex, sections/, references.bib, figures/), PDF, highlights, cover letter
`-- notebooks/               # Reproducible Google Colab L4 execution notebook
```

## Public Physical Hardware Datasets (External DOIs)

- **D1 (Gotelli et al., 2026, Multi-sensor TDCR rig):** `https://doi.org/10.6084/m9.figshare.31990188.v3`
- **D2 (Shentu et al., 2026, OpenCR 9-tendon hardware prototypes):** `https://github.com/ContinuumRoboticsLab/opencr-mujoco`
- **D3 (Zenodo, 2025, Soft pneumatic hysteresis corpus):** `https://doi.org/10.5281/zenodo.15584329`

## Reproducing Figures and Statistical Audits Locally

```bash
python scripts/compute_r4_posthoc_stats.py
python scripts/generate_q1_figures.py
```

All figures read directly from the committed `results/*.json` and `visual_proof_v2/*.json` artifacts.
