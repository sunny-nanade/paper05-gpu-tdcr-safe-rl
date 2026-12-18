# Cover Letter — *Robotics and Autonomous Systems* (Elsevier)

**Date:** December 18, 2026  
**To:** The Editors-in-Chief, *Robotics and Autonomous Systems*  
**Publication Track:** Traditional Subscription Track (\$0.00 APC)  

Dear Editors-in-Chief,

Please consider our original research article entitled **"GPU-Accelerated Soft Tendon-Driven Continuum Robotics in MuJoCo 4.1: Cross-Backend Physics Verification, Hardware-Calibrated Residual Hysteresis Digital Twins, and Safety-Certified Whole-Body Contact-Rich Reinforcement Learning"** for publication in *Robotics and Autonomous Systems*.

Soft tendon-driven continuum robots (TDCRs) offer transformative compliance for confined inspection and delicate whole-body manipulation, yet scaling physics-faithful, safety-certified reinforcement learning (RL) and morphology co-design has remained constrained by slow CPU Cosserat solvers, unverified GPU contact kernels, unmodeled tendon–sheath hysteresis, and safety violations under external contact shocks. Our manuscript resolves these four bottlenecks within a single reproducible, zero-proprietary-hardware framework:

1. **Formal ASME V&V 10 Cross-Backend GPU Verification:** Across 1,000 exact Cosserat statics equilibria, 20 dynamic trajectories, three physics backends (CPU, Warp, and MJX in MuJoCo 4.1.0), and 4,096 parallel GPU worlds, we isolate exact single-precision stiffness boundaries (compliant 3D-printed TPU vs. 200 GPa spring steel), document MJX 4.1.0's missing `(cylinder, box)` collision kernel, and verify `capsule+elliptic` Warp models to 20 nm parity at up to 5.61 million steps/s (133.6×).
2. **Independent Multi-Laboratory Digital Twin Calibration:** We validate `PI-ResTDCR v2` across three independent public physical laboratory corpora (Gotelli et al. 2026 multi-sensor TDCR rig, OpenCR 9-tendon hardware prototypes, and a 240,001-sample soft pneumatic hysteresis corpus), reporting both dominant hysteretic gains (67.1%–97.7% RMSE reductions vs. physics-nominal models) and transparent small-sample leave-one-trial-out ties, while grounding all RL safety bounds directly in real hardware percentiles.
3. **Strictly Passive Coupled Exact-KKT ISSf-TCC-CBF Safety Filtering (ISO 10218-2:2025):** Embedding proximal–distal tendon routing coupling, 5-iteration active-set KKT projection ($\le 12~\mu\text{s}$/robot/step), passive asymmetric unloading, and ISO 10218-2:2025 Clause 5.10 / Annex M deadzone SSM+PFL into 10-seed `rliable` RL (240 isolated evaluations), we achieve 90.17% safe success IQM under zero-shot adversarial hysteresis and a 4.2 N lateral shock (unanimously outperforming all five baselines at $p_{\text{Holm}} = 0.0049$), verify 0.0% zero-shot CPU MuJoCo 4.1.0 violations, and transparently characterize the nominal-vs.-ISSf conservatism frontier on dynamic payload pushing.
4. **Multi-Objective NSGA-II Variable-Stiffness Co-Design & Visual Verification:** We co-optimize six 3D-printable morphology variables jointly with safe RL, discovering a $4.4\times$ proximal-to-distal stiffness taper ($k=[1.19, 0.74, 0.27]\,\text{N}\cdot\text{m/rad}$) that expands 3D Pareto hypervolume by $+8.38\%$ over fixed uniform designs and boosts 5-seed paired combined safe success by $+20.04\%$ ($56.95\% \to 76.99\%$) and zero-shot adversarial `T4` transfer to $88.91\% \pm 4.30\%$ with $0.0\%$ ISO force violations across all five seeds. Synchronized 3D MuJoCo 4.1.0 rollout videos (Supplementary Video 1) and our full open-source GitHub replication archive (`https://github.com/sunny-nanade/paper05-gpu-tdcr-safe-rl`) are provided alongside the manuscript.

This manuscript is original, has not been published previously, is not under consideration elsewhere, and has zero content or experimental overlap with any prior work by the author. All authors have approved the submission and declare no competing interests.

Thank you for your time and consideration.

Sincerely,  
**Dr. Sunny Nanade**  
Department of Mechanical Engineering, MPSTME, SVKM's NMIMS, Mumbai, India  
Email: sunny.nanade@nmims.edu | ORCID: 0000-0001-7098-1084
