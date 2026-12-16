# Paper 05 — GPU-Accelerated Soft Tendon-Driven Continuum Robotics (MuJoCo 4.1 / Warp + Multi-Lab Hardware Twins + Safe RL + Co-Design)

**Principal Investigator:** Dr. Sunny Nanade (MPSTME, SVKM's NMIMS, Mumbai)  
**Target Standard:** Clarivate WoS SCIE Q1 (\$0.00 APC Traditional Subscription Track — *Robotics and Autonomous Systems* / *Mechanism and Machine Theory*)  
**Engineering Norms:** `ASME V&V 10`, `ASME V&V 40`, `ISO 10218-1:2025` & `ISO 10218-2:2025` (Annex M & N), IEEE RAS Replicable Robotics Guidelines, DeepMind `rliable` (10-seed IQM + Holm–Bonferroni).

## Multi-Lab Real-Hardware Open Datasets
- **D1 (`10.6084/m9.figshare.31990188.v3`, Sept 2026, 2.69 GB):** Multi-sensor TDCR (Mark-10 tendon tensions, FBG optical shapes & curvatures, ATI 6-DOF base wrench, OptiTrack mocap, 6-DOF physical contact wrench).
- **D2 (`ContinuumRoboticsLab/opencr-mujoco`, MIT, Jun 2026):** `ftdcr_v4` & `ftdcr_v6` physical 3-segment TDCR mocap SysID + 1,000 `SoRoSim` Cosserat static shapes (Spring Steel & 3D-printed TPU) + 20 dynamic 200-Hz trajectories.
- **D3 (`10.5281/zenodo.15584329`, CC-BY 4.0, 10.4 MB):** Experimental soft pneumatic actuator hysteresis loops (cross-actuation generalization).

## 5-Level Escalation Ladder
- **Phase 0 (`v0.1.0-phase0`):** Colab GPU (`L4`/`A100`), `MuJoCo 4.1.0` + `MuJoCo Warp 4.1.0` + `MJX` spatial-tendon/spool smoke test & `D1`–`D3` dataset audit.
- **Level 1 (`Phase 1`):** `ASME V&V 10` 3-way CPU vs. `MJX` vs. `MuJoCo Warp` Cosserat verification & 1→4,096 world scaling.
- **Level 2 (`Phase 2`):** Multi-lab Physics-Informed Residual Hysteresis Digital Twin (`PI-ResTDCR`) beating deterministic SysID & black-box baselines ($\ge 35\%$ RMSE reduction).
- **Level 3–4 (`Phase 3`):** Progressive `mjlab` + `RSL-RL` whole-body contact-rich curriculum + GPU-batched `TCC-CBF` (`ISO 10218-2:2025` Annex M) + Real-Data `ResDR` + zero-shot Real-Twin transfer (10 seeds × 6 methods).
- **Level 5 (`Phase 4–5`):** Multi-objective `Optuna` NSGA-II 3D-printable variable-stiffness co-design + `TinyTeX` / `q1-bib-gate` manuscript build.

## Cloud Architecture
- **GitHub (Private):** Source of truth for code, configs, notebooks, tags, and compact verified JSON/CSV ledgers.
- **Google Drive (`/MyDrive/Paper05_GPU_TDCR/`):** Heavy datasets, checkpoints, raw rollouts, MP4 renders, and live `heartbeat.json`.
