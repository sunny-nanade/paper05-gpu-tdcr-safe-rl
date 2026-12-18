# Paper 05 — GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1

**Manuscript:** *GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1: Cross-Backend Physics Verification, Hardware-Calibrated Residual Hysteresis Digital Twins, and Safety-Certified Whole-Body Contact-Rich Reinforcement Learning*  
**Author:** Dr. Sunny Nanade (`sunny.nanade@nmims.edu`, ORCID `0000-0001-7098-1084`), MPSTME, SVKM's NMIMS, Mumbai, India  
**Target Venue:** *Robotics and Autonomous Systems* (Elsevier, Traditional Subscription Track)

---

## Verified Headline Artifacts (`v2.0.0-reviewer-proof`)

| Module | Artifact | Headline Verified Metric |
| :--- | :--- | :--- |
| **Phase 0** | `results/phase0_gate_report.json` | MuJoCo `3.11.0 -> 4.1.0` improved CPU-vs-Warp spatial-tendon parity **5,522×** (`1.1044 -> 0.0002 mm`) |
| **Phase 1** | `results/phase1_vv10_1abc_verified.json`, `results/study_1d_gpu_scaling_verified.json` | TPU Cosserat convergence **`1.155 mm` (`0.289% L`, `0/2000` NaNs)**; `capsule+elliptic` **`20 nm`** CPU–Warp parity; **`5.61M` steps/s (`133.6×`)** at 4,096 worlds on NVIDIA L4 |
| **Phase 2 + H1** | `results/phase2_multilab_v032_verified.json`, `results/h1_real_vs_twin_waveforms.json` | `PI-ResTDCR v2` across D1 (Tension `-67.1%`, FBG `-88.2%`), D2 (`ftdcr_v4` `-74.2%`, `ftdcr_v6` `-71.8%`), D3 (Pneumatic `-97.7%`, `-86.0%` vs GRU) + direct real-hardware waveform & hysteresis loop overlays (Fig. 3B) |
| **Phase 3** | `results/phase3_safe_rl_v070_verified.json` | 240 isolated 10-seed evals: **`90.17%`** safe IQM on `T4_AdversarialRealTwin` (`0%` T, `0%` κ, `0.55%` F; **$p_{\text{Holm}}=0.0049$** vs all 5 baselines); **`0.0%` CPU MuJoCo 4.1.0 violations** |
| **H2 Hardening** | `results/h2_contact_ablation_adaptive_report.json` | **8-way mechanistic CBF ablation** (`2,560` eps/variant: No-SSM `0.07%`, Active-Retract `0.39%` / `30 N`, Cosine `10.4×` viol, KKT `k=1..5` monotonic `13.48% -> 0.82%`); **`0.0%` native `mj_contactForce` violations** across `T1`–`T4`; online load-cell **`P0_Adaptive`** (`T2` `51.24%`, `T3` `94.20%` w/ `0%` viol, `T4` `90.56%`) |
| **Phase 4 + H3** | `results/phase4_v2_48trials_report.json`, `results/phase4_v2_48trials.csv`, `results/phase4_codesign_v071_verified.json` | **48-trial (4-gen) `NSGA-II`** expands 3D Pareto HV **`+38.59%`** (`0.5355 -> 0.7421`); **10-seed paired Wilcoxon** `10/10` win (`+28.60%` mean gain, `60.32% -> 92.32%` IQM, **$p = 0.000977$**, `T3 = 97.59%`) + honest **morphological-overfitting discovery** (`Trial_34` `l3=50 mm` vs monotonic tapers `Trial_05` `T4=92.58%` / `Trial_12` `88.91% ± 4.30%`) |
| **3D Videos (H4)** | `visual_proof_v2/video_{T1,T2,T3,T4}_v2.mp4`, `video_Phase4_Uniform_vs_CoDesigned.mp4` | 5 unobstructed H.264 MuJoCo 4.1.0 3D rollouts (`B2_UnconstrainedPPO` vs `Ours P0_Adaptive` + glowing gold target + native `mj_contactForce` HUD) |
| **Manuscript** | `manuscript/main.pdf`, `manuscript/main_Overleaf_Ready.zip` | Zero-hallucination `q1-bib-gate` passed (`0` errors, `0` retractions); TinyTeX `q1-latex-build` clean (`0` overfull hboxes, 7 vector figures, 6 tables) |

---

## Repository Structure
- `src/`: Parametric MuJoCo 4.1.0 MJCF builder, ASME V&V 10 suite, `PI-ResTDCR v2` digital twin, vectorized GPU Exact-KKT `ISSf-TCC-CBF` filter, 10-seed Safe RL harness, H1–H4 hardening suite (`hardening_h1_real_waveforms.py`, `hardening_h2_cbf_and_contact_audit.py`, `phase4_codesign_v2.py`, `render_verification_videos_v2.py`).
- `results/`: SHA-256 verified JSON and CSV outputs from NVIDIA L4 GPU runs.
- `visual_proof_v2/`: 5 upgraded unobstructed H.264 MP4 verification videos (`video_T1_v2`–`video_T4_v2` + `video_Phase4`), keyframe strip, and synchronized telemetry JSONs (legacy `v1` rollouts retained in `visual_proof/`).
- `scripts/generate_q1_figures.py`: Deterministic 600-DPI vector PDF figure generator reading strictly from `results/` and `visual_proof_v2/`.
- `manuscript/`: Complete Elsevier `elsarticle` LaTeX source, DOI-verified `references.bib`, `claims_audit_ledger.csv` (28 verified claims `C01`–`C28`), `highlights.txt`, `cover_letter.md`, compiled `main.pdf`, and `main_Overleaf_Ready.zip`.
