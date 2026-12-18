# Cover Letter — *Robotics and Autonomous Systems* (Elsevier)

**Date:** December 18, 2026  
**To:** The Editors-in-Chief, *Robotics and Autonomous Systems*  
**Publication Track:** Traditional Subscription Track (\$0.00 APC)  

Dear Editors-in-Chief,

Please consider our original research article entitled **"GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1: Cross-Backend Physics Verification, Hardware-Calibrated Residual Hysteresis Digital Twins, and Safety-Certified Whole-Body Contact-Rich Reinforcement Learning"** for publication in *Robotics and Autonomous Systems*.

Soft tendon-driven continuum robots (TDCRs) offer transformative compliance for confined inspection and delicate whole-body manipulation, yet scaling physics-faithful, safety-certified reinforcement learning (RL) and morphology co-design has remained constrained by slow CPU Cosserat solvers, unverified GPU contact kernels, unmodeled tendon–sheath hysteresis, and safety violations under external contact shocks. Our manuscript resolves these four bottlenecks within a single reproducible, zero-proprietary-hardware framework:

1. **Formal ASME V&V 10 Cross-Backend GPU Verification:** Across 1,000 exact Cosserat statics equilibria, 20 dynamic trajectories, three physics backends (CPU, Warp, and MJX in MuJoCo 4.1.0), and 4,096 parallel GPU worlds, we isolate exact single-precision stiffness boundaries (compliant 3D-printed TPU vs. 200 GPa spring steel), document MJX 4.1.0's missing `(cylinder, box)` collision kernel, and verify `capsule+elliptic` Warp models to 20 nm parity at up to 5.61 million steps/s (133.6×).
2. **Independent Multi-Laboratory Digital Twin Calibration & Real-Hardware Waveforms:** We validate `PI-ResTDCR v2` across three independent public physical laboratory corpora (Gotelli et al. 2026 multi-sensor TDCR rig, OpenCR 9-tendon hardware prototypes, and a 240,001-sample soft pneumatic hysteresis corpus), overlaying predicted waveforms and hysteresis phase loops directly against real physical sensors (67.1%–97.7% RMSE reductions vs. physics-nominal models) while transparently reporting small-sample leave-one-trial-out ties.
3. **Strictly Passive Coupled Exact-KKT ISSf-TCC-CBF Safety Filtering, 8-Way Ablation, & Native `mj_contactForce` Audit (ISO 10218-2:2025):** Across 280 isolated 10-seed `rliable` evaluations, our filter achieves 90.17% safe success IQM under zero-shot adversarial hysteresis and a 4.2 N lateral shock (unanimously beating all five baselines at $p_{\text{Holm}} = 0.0049$). An 8-way mechanistic ablation (2,560 rollouts/variant) isolates every filter term, a native MuJoCo 4.1.0 `mj_contactForce` audit confirms 0.0% native ISO violations across all four tasks ($\le 5.38\,\text{N}$), and an online winch-load-cell adaptive estimator (`P0_Adaptive`) nearly doubles dynamic pushing (`T2`: $26.95\% \to 51.24\%$) while reaching 94.20% (0.0% violations) on `T3` and 90.56% on `T4`.
4. **48-Trial NSGA-II Variable-Stiffness Co-Design, 10-Seed Wilcoxon Audit, & 5× Unobstructed 3D Rollout Videos:** Expanding evolutionary search to 48 trials (4 generations) yields a $+38.59\%$ 3D Pareto hypervolume gain ($0.5355 \to 0.7421$) and a unanimous 10/10 paired-seed Wilcoxon win ($+28.60\%$ mean safe gain, $60.32\% \to 92.32\%$ IQM, $p = 0.000977$, `T3` $= 97.59\%$), while transparently uncovering morphological overfitting under unoptimized shocks ($l_3 = 50\,\text{mm}$ dropping to $22.59\%$ on `T4` vs. monotonic shock-resilient tapers achieving $88.91\%\text{--}92.58\%$ with 0.0% ISO violations). Five unobstructed side-by-side 3D MuJoCo 4.1.0 rollout videos (Supplementary Video 1) and our full open-source GitHub replication archive (`https://github.com/sunny-nanade/paper05-gpu-tdcr-safe-rl`) accompany the manuscript.

This manuscript is original, has not been published previously, is not under consideration elsewhere, and has zero content or experimental overlap with any prior work by the author. All authors have approved the submission and declare no competing interests.

Thank you for your time and consideration.

Sincerely,  
**Dr. Sunny Nanade**  
Department of Mechanical Engineering, MPSTME, SVKM's NMIMS, Mumbai, India  
Email: sunny.nanade@nmims.edu | ORCID: 0000-0001-7098-1084
