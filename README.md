# Paper 05 — GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1

**Manuscript:** *GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1: Cross-Backend Physics Verification, Hardware-Calibrated Residual Hysteresis Digital Twins, and Safety-Filtered Whole-Body Contact-Rich Reinforcement Learning*  
**Author:** Dr. Sunny Nanade (`sunny.nanade@nmims.edu`, ORCID `0000-0001-7098-1084`), MPSTME, SVKM's NMIMS, Mumbai, India  
**Target Venue:** *Robotics and Autonomous Systems* (Elsevier, Traditional Subscription Track)

---

## Verified Headline Artifacts (`v3.0.0-r2-bulletproof`)

| Module | Artifact | Headline Verified Metric |
| :--- | :--- | :--- |
| **Phase 0** | `results/phase0_gate_report.json` | MuJoCo `3.11.0 -> 4.1.0` improved CPU-vs-Warp spatial-tendon parity **5,522×** (`1.1044 -> 0.0002 mm`) |
| **Phase 1** | `results/phase1_vv10_1abc_verified.json`, `results/study_1d_gpu_scaling_verified.json` | TPU Cosserat convergence **`1.155 mm` (`0.289% L`, `0/2000` NaNs)**; `capsule+elliptic` **`20 nm`** CPU–Warp parity; **`5.61M` steps/s (`133.6×`)** at 4,096 worlds on NVIDIA L4 |
| **Phase 2 + H1** | `results/phase2_multilab_v032_verified.json`, `results/h1_real_vs_twin_waveforms.json` | `PI-ResTDCR v2` across D1 (Tension `-67.1%`, FBG `-88.2%`), D2 (`ftdcr_v4` `-74.2%`, `ftdcr_v6` `-71.8%`), D3 (Pneumatic `-97.7%`, `-86.0%` vs GRU) + direct real-hardware waveform & hysteresis loop overlays |
| **Phase 3** | `results/phase3_safe_rl_v070_verified.json` | 240 core 10-seed evals: **`90.17%`** safe IQM on `T4_AdversarialRealTwin` (`0%` T, `0%` κ, `0.55%` F; 1-sided **$p_{\text{Holm}}=0.0049$**, 2-sided floor `0.0098` vs all 5 baselines); `0.0%` CPU violations |
| **H2 + R2 Part 1** | `results/h2_contact_ablation_adaptive_report.json`, `results/r2_part1_safety_and_dt_report.json` | **3-regime ablations** (frozen `P0`, frozen `B2`, retrained 3-seed: passivity & SSM causally essential; KKT `max_res = 9.54e-7` at `k=5`); **Beyond-bound OOD** (`ρ≤1.40, 5.2 N`: `+10.94 pp` over matched-`ρ` `B4`, `3.4×` fewer T viol); **Noisy/delayed `P0_Adaptive`** (`89.06%` on `T4` at `0.50 N / 20 ms`); **`0/240` native `mj_contactForce` viol/task** (Clopper–Pearson 95% CI `[0.00, 1.53]%`); **`Δt = 1 ms` vs `2 ms` closed-loop invariance** (`94.06%` vs `94.06%`) |
| **Phase 4 + R2 Part 2** | `results/r2_part2_codesign_report.json`, `results/r2_part2_random_48trials.csv`, `results/r2_part2_adv_nsga2_24trials.csv` | **Clean non-degenerate 3D HV (`≥20%`):** Uniform `0.5365` → Random-48 `0.7182` (`+33.87%`) → `NSGA-II-48` `0.7291` (`+35.90%` vs uniform, `+1.51%` vs Random-48); **Unified 10-seed audit:** `Trial_34` fails `T4` via `74.8%` $\kappa$ breaches (`98.6%` task succ); inverted `Trial_01` (`92.7%`) & monotonic `Trial_12` (`88.5%`) preserve shock resilience; **Adversarial-in-the-Loop `AdvNSGA2_Trial_01`** hits **`95.31%` `T4` IQM, `0.00%` violations across all 10 seeds (`0/2,560`), two-sided $p=0.00195$** |
| **3D Videos (H4)** | `visual_proof_v2/video_{T1,T2,T3,T4}_v2.mp4`, `video_Phase4_Uniform_vs_CoDesigned.mp4` | 5 unobstructed H.264 MuJoCo 4.1.0 3D rollouts (`B2_UnconstrainedPPO` vs `Ours P0_Adaptive` + glowing gold target + native `mj_contactForce` HUD) |
| **Manuscript** | `manuscript/main.pdf`, `manuscript/main_Overleaf_Ready.zip` | Zero-hallucination `q1-bib-gate` passed (`53/53`, `0` errors, `0` retractions); TinyTeX `q1-latex-build` clean (`0` overfull hboxes, 7 vector figures, 6 tables) |
