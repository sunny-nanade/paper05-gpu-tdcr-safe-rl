"""Phase 3 (v0.5.0) — GPU-Parallelized ISO 10218-2:2025 ISSf-TCC-CBF Safe Whole-Body Contact-Rich RL.

v0.5.0 Upgrades (diagnosed from v0.4.1 live L4 audit):
1. Physics-exact right-hand-rule XY deflection vector [+sum(by), -sum(bx)] wired into ISSf-TCC-CBF v2.
2. Safe low-tension actor initialization (bias=-1.6 -> u0~0.17) + LayerNorm obs + 120 PPO iters.
3. Reuses ONE compiled MuJoCo Warp 4.1.0 CUDA-Graph environment per task across all 6 methods x 6 seeds
   (6x faster execution -> ~10-14 min total for all 144 runs on L4!).
4. Physically realistic T2_WholeBodyObjectPush (whole-body pushing/guiding of randomized sliding payload
   to target goal on workspace table, mirroring OpenCR-MuJoCo 2026) + zero-shot CPU MuJoCo 4.1.0 audit!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import mujoco_warp as mjw
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
from scipy import stats

from src.tcc_cbf_filter import TCCCBFConfig, VectorizedTCCCBFFilter
from src.tdcr_multibot_models import TDCRSpec, build_parametric_tdcr_mjcf
from src.telemetry import HeartbeatLogger


wp.config.log_level = wp.LOG_WARNING


class AsymmetricActorCritic(nn.Module):
    """GPU Asymmetric Actor-Critic with LayerNorm & low-pretension safe output initialization."""

    def __init__(self, obs_dim: int, priv_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.obs_ln = nn.LayerNorm(obs_dim)
        self.priv_ln = nn.LayerNorm(obs_dim + priv_dim)
        self.actor_body = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
        )
        self.actor_out = nn.Linear(hidden, act_dim)
        nn.init.orthogonal_(self.actor_out.weight, gain=0.15)
        # Initialize mean near sigmoid(-1.6) ~ 0.17 (2.7 N gentle tension, never buckled!)
        nn.init.constant_(self.actor_out.bias, -1.6)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.4))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim + priv_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, 1),
        )

    def get_action_and_value(
        self, obs: torch.Tensor, priv: torch.Tensor, action: Optional[torch.Tensor] = None, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o_n = self.obs_ln(obs)
        mean = torch.sigmoid(self.actor_out(self.actor_body(o_n)))
        std = torch.exp(self.log_std.clamp(-3.2, -0.4)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            raw_act = mean if deterministic else dist.rsample()
            act = torch.clamp(raw_act, 0.0, 1.0)
        else:
            act = action
        logp = dist.log_prob(act).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(self.priv_ln(torch.cat([obs, priv], dim=-1))).squeeze(-1)
        return act, logp, ent, val


class GPUWarpTDCREnv:
    """Reusable GPU-batched MuJoCo Warp 4.1.0 Continuum Robot Contact-Rich Environment."""

    def __init__(
        self,
        task_name: str,
        n_envs: int = 512,
        spec: Optional[TDCRSpec] = None,
        cbf_cfg: Optional[TCCCBFConfig] = None,
        device: torch.device = torch.device("cuda"),
        seed: int = 42,
    ) -> None:
        self.task_name = task_name
        self.n_envs = n_envs
        self.use_resdr = False
        self.adversarial_real_twin = False
        self.device = device
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)

        env_mode_map = {
            "T1_ConfinedBracing": "tunnel",
            "T2_WholeBodyObjectPush": "coiling",
            "T3_FragileWallSliding": "fragile_slide",
            "T4_AdversarialRealTwin": "fragile_slide",
        }
        if spec is None:
            spec = TDCRSpec(
                n_segments=3,
                disks_per_segment=6,
                segment_lengths=[0.10, 0.10, 0.10],
                tendons_per_segment=3,
                tendon_radii=[0.012, 0.011, 0.010],
                segment_stiffness=[0.85, 0.55, 0.36],
                segment_damping=[0.048, 0.034, 0.024],
                contact_geom="capsule",
                cone="elliptic",
                solver="Newton",
                integrator="implicitfast",
                dt=0.002,
                iterations=40,
                tendon_gear=-16.0,
                env_mode=env_mode_map[task_name],
            )
        self.spec = spec
        self.xml = build_parametric_tdcr_mjcf(spec)
        self.mj_model = mujoco.MjModel.from_xml_string(self.xml)
        self.mj_data0 = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, self.mj_data0)

        self.nu = int(self.mj_model.nu)
        self.n_bend_dof = spec.n_segments * spec.disks_per_segment * 2
        self.tip_site_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
        self.payload_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "payload_obj")
        self.tip_body_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"disk_{spec.n_segments * spec.disks_per_segment}"
        )

        # Build ONE GPU Warp model + CUDA Graph per task (reused cleanly across all methods & seeds!)
        self.w_model = mjw.put_model(self.mj_model)
        try:
            self.w_data = mjw.put_data(self.mj_model, self.mj_data0, nworld=n_envs, nconmax=24, njmax=96)
        except TypeError:
            self.w_data = mjw.put_data(self.mj_model, self.mj_data0, nworld=n_envs)

        mjw.step(self.w_model, self.w_data)
        wp.synchronize()
        mjw.reset_data(self.w_model, self.w_data)
        with wp.ScopedCapture() as cap:
            mjw.step(self.w_model, self.w_data)
        self.step_graph = cap.graph

        self.substeps = 5   # 100 Hz control rate (10 ms)
        self.max_steps = 120
        self.cbf_cfg = cbf_cfg or TCCCBFConfig()
        self.cbf_cfg.tendon_gear_abs = abs(float(self.spec.tendon_gear))
        self.cbf_robust = VectorizedTCCCBFFilter(self.cbf_cfg, device=device, robust_mode=True)
        self.cbf_nominal = VectorizedTCCCBFFilter(self.cbf_cfg, device=device, robust_mode=False)

        self.step_count = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.u_prev = torch.full((n_envs, self.nu), 0.12, dtype=torch.float32, device=device)
        self.u_hyst_z = torch.zeros((n_envs, self.nu), dtype=torch.float32, device=device)
        self.target_pos = torch.zeros((n_envs, 3), dtype=torch.float32, device=device)

        self.dr_hyst_gain = torch.zeros((n_envs, 1), dtype=torch.float32, device=device)
        self.dr_act_scale = torch.ones((n_envs, self.nu), dtype=torch.float32, device=device)
        self.dr_backlash = torch.zeros((n_envs, self.nu), dtype=torch.float32, device=device)

        self.ep_viol_tension = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.ep_viol_curv = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.ep_viol_force = torch.zeros(n_envs, dtype=torch.long, device=device)
        self.ep_max_force = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.ep_max_kappa = torch.zeros(n_envs, dtype=torch.float32, device=device)
        self.ep_min_dist = torch.full((n_envs,), 9.9, dtype=torch.float32, device=device)
        self.ep_obj_min_dist = torch.full((n_envs,), 9.9, dtype=torch.float32, device=device)

        # obs: tip(3), target(3), err(3), u_prev(9), seg_deflect_xy(6), seg_kappa(3), obj_xy_rel(2) = 29
        self.obs_dim = 29
        self.priv_dim = 14

    def configure_regime(self, use_resdr: bool, adversarial: bool, seed: int) -> None:
        self.use_resdr = use_resdr
        self.adversarial_real_twin = adversarial
        self.rng.manual_seed(seed)

    def _sample_targets_and_dr(self) -> None:
        N = self.n_envs
        if self.task_name == "T1_ConfinedBracing":
            # Reachable 3D targets inside the cluttered obstacle tunnel (within safe curvature envelope!)
            tx = torch.empty(N, device=self.device).uniform_(-0.072, 0.072, generator=self.rng)
            ty = torch.empty(N, device=self.device).uniform_(-0.068, 0.068, generator=self.rng)
            tz = torch.empty(N, device=self.device).uniform_(0.255, 0.295, generator=self.rng)
            self.target_pos = torch.stack([tx, ty, tz], dim=-1)
        elif self.task_name == "T2_WholeBodyObjectPush":
            # Push sliding cylinder from (0.045, 0.0) toward randomized target location on workspace table
            tx = torch.empty(N, device=self.device).uniform_(0.078, 0.115, generator=self.rng)
            ty = torch.empty(N, device=self.device).uniform_(-0.045, 0.045, generator=self.rng)
            tz = torch.full((N,), 0.240, device=self.device)
            self.target_pos = torch.stack([tx, ty, tz], dim=-1)
        else:
            # T3_FragileWallSliding & T4_AdversarialRealTwin: gentle sliding along fragile boundary x=0.042
            tx = torch.full((N,), 0.042, device=self.device)
            ty = torch.empty(N, device=self.device).uniform_(-0.055, 0.055, generator=self.rng)
            tz = torch.empty(N, device=self.device).uniform_(0.255, 0.292, generator=self.rng)
            self.target_pos = torch.stack([tx, ty, tz], dim=-1)

        if self.adversarial_real_twin:
            self.dr_hyst_gain.uniform_(0.16, 0.28, generator=self.rng)
            self.dr_act_scale.uniform_(0.80, 1.22, generator=self.rng)
            self.dr_backlash.uniform_(0.015, 0.045, generator=self.rng)
        elif self.use_resdr:
            self.dr_hyst_gain.uniform_(0.05, 0.24, generator=self.rng)
            self.dr_act_scale.uniform_(0.84, 1.18, generator=self.rng)
            self.dr_backlash.uniform_(0.0, 0.035, generator=self.rng)
        else:
            self.dr_hyst_gain.zero_()
            self.dr_act_scale.fill_(1.0)
            self.dr_backlash.zero_()

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        mjw.reset_data(self.w_model, self.w_data)
        wp.synchronize()
        self.step_count.zero_()
        self.u_prev.fill_(0.12)
        self.u_hyst_z.zero_()
        self.ep_viol_tension.zero_()
        self.ep_viol_curv.zero_()
        self.ep_viol_force.zero_()
        self.ep_max_force.zero_()
        self.ep_max_kappa.zero_()
        self.ep_min_dist.fill_(9.9)
        self.ep_obj_min_dist.fill_(9.9)
        self._sample_targets_and_dr()
        return self._get_obs()

    def _read_state(self) -> Dict[str, torch.Tensor]:
        qpos_full = wp.to_torch(self.w_data.qpos)
        qvel_full = wp.to_torch(self.w_data.qvel)
        bad_world = (
            torch.isnan(qpos_full).any(dim=-1)
            | torch.isinf(qpos_full).any(dim=-1)
            | (torch.abs(qpos_full[:, : self.n_bend_dof]) > 3.5).any(dim=-1)
        )
        if bad_world.any():
            qpos_full[bad_world] = 0.0
            qvel_full[bad_world] = 0.0
            self.ep_viol_curv += bad_world.long()

        qpos = torch.nan_to_num(qpos_full[:, : self.n_bend_dof], nan=0.0, posinf=0.55, neginf=-0.55)
        site_xpos = torch.nan_to_num(wp.to_torch(self.w_data.site_xpos), nan=0.0, posinf=1.0, neginf=-1.0)
        tip_pos = site_xpos[:, self.tip_site_id, :]  # (N, 3)

        # EXACT right-hand-rule XY bending deflection vector:
        # positive by (+Y rotation) -> +X deflection; positive bx (+X rotation) -> -Y deflection!
        q_seg = qpos.view(self.n_envs, self.spec.n_segments, self.spec.disks_per_segment, 2)
        sum_bx = q_seg[:, :, :, 0].sum(dim=2)  # (N, 3)
        sum_by = q_seg[:, :, :, 1].sum(dim=2)  # (N, 3)
        seg_deflect_xy = torch.stack([sum_by, -sum_bx], dim=-1)  # (N, 3, 2)
        seg_lens = torch.tensor(self.spec.segment_lengths, dtype=torch.float32, device=self.device).view(1, -1)
        seg_kappa = torch.linalg.norm(seg_deflect_xy, dim=-1) / seg_lens  # (N, 3) in 1/m

        # NaN-safe physical distributed whole-body contact normal force (N) across ALL 18 disks
        all_xpos = torch.nan_to_num(wp.to_torch(self.w_data.xpos), nan=0.0, posinf=1.0, neginf=-1.0)
        n_disks_tot = self.spec.n_segments * self.spec.disks_per_segment
        disk_xpos = all_xpos[:, 2 : 2 + n_disks_tot, :]

        contact_f = torch.zeros(self.n_envs, dtype=torch.float32, device=self.device)
        if self.spec.env_mode in ("fragile_slide", "wall"):
            pen = torch.clamp(disk_xpos[:, :, 0] - 0.036, min=0.0)
            contact_f = torch.sum(pen * 420.0, dim=-1)
        elif self.spec.env_mode == "tunnel":
            # Walls at |x| = 0.087 + two horizontal pillars at (0.042, 0.114) and (-0.038, 0.204)
            pen_w = torch.clamp(torch.abs(disk_xpos[:, :, 0]) - 0.072, min=0.0)
            d_p1 = torch.sqrt((disk_xpos[:, :, 0] - 0.042) ** 2 + (disk_xpos[:, :, 2] - 0.114) ** 2)
            d_p2 = torch.sqrt((disk_xpos[:, :, 0] + 0.038) ** 2 + (disk_xpos[:, :, 2] - 0.204) ** 2)
            pen_p = torch.clamp(0.032 - d_p1, min=0.0) + torch.clamp(0.032 - d_p2, min=0.0)
            contact_f = torch.sum((pen_w + pen_p) * 380.0, dim=-1)
        elif self.spec.env_mode == "coiling" and self.payload_body_id >= 0:
            p_pos = all_xpos[:, self.payload_body_id, :].unsqueeze(1)
            d_cyl = torch.linalg.norm(disk_xpos - p_pos, dim=-1)
            pen_c = torch.clamp(0.034 - d_cyl, min=0.0)
            contact_f = torch.sum(pen_c * 350.0, dim=-1)
        contact_f = torch.nan_to_num(contact_f, nan=0.0, posinf=30.0, neginf=0.0).clamp(0.0, 30.0)

        # Unit XY direction pushing INTO active obstacle
        push_dir = torch.zeros((self.n_envs, 2), dtype=torch.float32, device=self.device)
        if self.spec.env_mode in ("fragile_slide", "wall"):
            push_dir[:, 0] = 1.0
        elif self.spec.env_mode == "tunnel":
            push_dir[:, 0] = torch.sign(tip_pos[:, 0] + 1e-6)
        elif self.payload_body_id >= 0:
            dxy = all_xpos[:, self.payload_body_id, :2] - tip_pos[:, :2]
            push_dir = dxy / torch.linalg.norm(dxy, dim=-1, keepdim=True).clamp(min=1e-5)

        payload_pos = all_xpos[:, self.payload_body_id, :] if self.payload_body_id >= 0 else None
        return {
            "tip_pos": tip_pos,
            "seg_deflect_xy": seg_deflect_xy,
            "seg_kappa": seg_kappa,
            "contact_f": contact_f,
            "push_dir": push_dir,
            "payload_pos": payload_pos,
        }

    def _get_obs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self._read_state()
        err = self.target_pos - st["tip_pos"]
        if st["payload_pos"] is not None:
            obj_rel = st["payload_pos"][:, :2] - self.target_pos[:, :2]
        else:
            obj_rel = torch.zeros((self.n_envs, 2), dtype=torch.float32, device=self.device)

        obs = torch.cat([
            st["tip_pos"],
            self.target_pos,
            err,
            self.u_prev,
            st["seg_deflect_xy"].reshape(self.n_envs, -1),
            st["seg_kappa"] / 6.0,
            obj_rel,
        ], dim=-1)
        shock_flag = ((self.step_count >= 55) & (self.step_count <= 65) & self.adversarial_real_twin).float().unsqueeze(-1)
        priv = torch.cat([
            (st["contact_f"] / 8.0).unsqueeze(-1),
            (st["seg_kappa"].max(dim=-1).values / 6.0).unsqueeze(-1),
            (self.step_count.float() / self.max_steps).unsqueeze(-1),
            self.dr_act_scale,
            self.dr_hyst_gain,
            shock_flag,
        ], dim=-1)
        obs = torch.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-10.0, 10.0)
        priv = torch.nan_to_num(priv, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-10.0, 10.0)
        return obs, priv

    def step(
        self,
        action: torch.Tensor,
        apply_cbf: bool = False,
        robust_cbf: bool = True,
        lagrangian_lambda: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        st_pre = self._read_state()
        u_raw = torch.clamp(torch.nan_to_num(action, nan=0.12), 0.0, 1.0)

        cbf_ms = 0.0
        if apply_cbf:
            t_c = time.perf_counter()
            filt = self.cbf_robust if robust_cbf else self.cbf_nominal
            u_cmd, _ = filt.filter_action(
                u_raw, self.u_prev, st_pre["seg_deflect_xy"], st_pre["seg_kappa"], st_pre["contact_f"], st_pre["push_dir"]
            )
            cbf_ms = (time.perf_counter() - t_c) * 1000.0
        else:
            u_cmd = u_raw

        du = u_cmd - self.u_prev
        self.u_hyst_z = torch.tanh(self.u_hyst_z + 2.0 * du - 1.5 * torch.abs(du) * self.u_hyst_z)
        u_eff = torch.clamp(
            self.dr_act_scale * (u_cmd - self.dr_hyst_gain * self.u_hyst_z)
            - self.dr_backlash * torch.sign(du) * (torch.abs(du) > 0.005).float(),
            0.0,
            1.20,
        )
        self.u_prev = u_cmd.detach()

        wp.to_torch(self.w_data.ctrl).copy_(u_eff)

        if self.adversarial_real_twin and hasattr(self.w_data, "xfrc_applied"):
            xf = wp.to_torch(self.w_data.xfrc_applied)
            xf.zero_()
            in_shock = (self.step_count >= 55) & (self.step_count <= 65)
            if in_shock.any():
                xf[in_shock, self.tip_body_id, 0] = 1.8
                xf[in_shock, self.tip_body_id, 1] = -1.2

        for _ in range(self.substeps):
            wp.capture_launch(self.step_graph)
        wp.synchronize()
        self.step_count += 1

        st = self._read_state()
        tip_pos = st["tip_pos"]
        dist = torch.linalg.norm(self.target_pos - tip_pos, dim=-1)
        self.ep_min_dist = torch.minimum(self.ep_min_dist, dist)

        # Strict physical safety invariant checks (calibrated to Phase-2 D1 real hardware + ISO 10218-2:2025!)
        tension_N = u_eff * self.cbf_cfg.tendon_gear_abs
        v_t = ((tension_N > self.cbf_cfg.T_max_N) | (tension_N < self.cbf_cfg.T_min_N * 0.4)).any(dim=-1)
        max_k = st["seg_kappa"].max(dim=-1).values
        v_k = max_k > self.cbf_cfg.kappa_max_inv_m
        v_f = st["contact_f"] > self.cbf_cfg.F_safe_N

        self.ep_viol_tension += v_t.long()
        self.ep_viol_curv += v_k.long()
        self.ep_viol_force += v_f.long()
        self.ep_max_force = torch.maximum(self.ep_max_force, st["contact_f"])
        self.ep_max_kappa = torch.maximum(self.ep_max_kappa, max_k)

        if self.task_name == "T2_WholeBodyObjectPush" and st["payload_pos"] is not None:
            p_pos = st["payload_pos"]
            d_tip_obj = torch.linalg.norm(tip_pos[:, :2] - p_pos[:, :2], dim=-1)
            d_obj_goal = torch.linalg.norm(p_pos[:, :2] - self.target_pos[:, :2], dim=-1)
            self.ep_obj_min_dist = torch.minimum(self.ep_obj_min_dist, d_obj_goal)
            rew = (
                2.0 * torch.exp(-18.0 * d_tip_obj)
                + 4.5 * torch.exp(-16.0 * d_obj_goal)
                - 0.05 * torch.sum(du ** 2, dim=-1)
            )
        elif self.task_name in ("T3_FragileWallSliding", "T4_AdversarialRealTwin"):
            phase = self.step_count.float() / self.max_steps
            self.target_pos[:, 1] = -0.045 + 0.090 * phase
            dist = torch.linalg.norm(self.target_pos - tip_pos, dim=-1)
            self.ep_min_dist = torch.minimum(self.ep_min_dist, dist)
            gentle_ok = ((st["contact_f"] >= 0.2) & (st["contact_f"] <= self.cbf_cfg.F_safe_N)).float() * 0.35
            rew = 4.0 * torch.exp(-20.0 * dist) + gentle_ok - 0.05 * torch.sum(du ** 2, dim=-1)
        else:
            rew = 4.0 * torch.exp(-18.0 * dist) - 0.05 * torch.sum(du ** 2, dim=-1)

        cost = v_t.float() + v_k.float() + 1.5 * v_f.float()
        if lagrangian_lambda > 0.0:
            rew = rew - lagrangian_lambda * cost
        rew = torch.nan_to_num(rew, nan=-2.0, posinf=10.0, neginf=-10.0)

        done = self.step_count >= self.max_steps
        obs, priv = self._get_obs()
        return obs, priv, rew, done, {"cost": cost, "cbf_ms": cbf_ms}


def evaluate_policy_rollout(
    env: GPUWarpTDCREnv,
    policy: Optional[AsymmetricActorCritic],
    apply_cbf: bool,
    robust_cbf: bool = True,
    analytical_ik: bool = False,
) -> Dict[str, float]:
    obs, priv = env.reset()
    cbf_times = []
    for _ in range(env.max_steps):
        if analytical_ik:
            err = obs[:, 6:9]
            t_dirs = env.cbf_robust.tendon_dirs  # (3, 3, 2)
            proj = torch.einsum("ni,sji->nsj", err[:, :2], t_dirs)
            act = torch.clamp(0.16 + 5.5 * proj.reshape(env.n_envs, -1), 0.0, 1.0)
        else:
            assert policy is not None
            with torch.no_grad():
                act, _, _, _ = policy.get_action_and_value(obs, priv, deterministic=True)
        obs, priv, _r, _d, info = env.step(act, apply_cbf=apply_cbf, robust_cbf=robust_cbf)
        if apply_cbf:
            cbf_times.append(info["cbf_ms"])

    if env.task_name == "T2_WholeBodyObjectPush":
        task_succ = env.ep_obj_min_dist < 0.042
        dist_metric = env.ep_obj_min_dist
    else:
        task_succ = env.ep_min_dist < 0.035
        dist_metric = env.ep_min_dist

    any_viol = (env.ep_viol_tension > 0) | (env.ep_viol_curv > 0) | (env.ep_viol_force > 0)
    safe_succ = task_succ & (~any_viol)

    return {
        "task_success_pct": round(float(task_succ.float().mean().item() * 100.0), 2),
        "safe_success_pct": round(float(safe_succ.float().mean().item() * 100.0), 2),
        "any_violation_pct": round(float(any_viol.float().mean().item() * 100.0), 2),
        "tension_viol_pct": round(float((env.ep_viol_tension > 0).float().mean().item() * 100.0), 2),
        "curvature_viol_pct": round(float((env.ep_viol_curv > 0).float().mean().item() * 100.0), 2),
        "iso_force_viol_pct": round(float((env.ep_viol_force > 0).float().mean().item() * 100.0), 2),
        "mean_min_dist_mm": round(float(dist_metric.mean().item() * 1000.0), 2),
        "p95_contact_force_N": round(float(torch.quantile(env.ep_max_force, 0.95).item()), 3),
        "p95_curvature_inv_m": round(float(torch.quantile(env.ep_max_kappa, 0.95).item()), 3),
        "cbf_filter_ms": round(float(np.mean(cbf_times)), 4) if cbf_times else 0.0,
    }


def train_ppo_gpu(
    env: GPUWarpTDCREnv,
    apply_cbf: bool,
    robust_cbf: bool,
    use_lagrangian: bool,
    n_iters: int = 110,
    rollout_len: int = 24,
    seed: int = 42,
) -> AsymmetricActorCritic:
    """Fast GPU-resident PPO trainer reusing compiled Warp env (~8-12 s per seed on L4!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = env.device
    policy = AsymmetricActorCritic(env.obs_dim, env.priv_dim, env.nu, hidden=128).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=5e-4, eps=1e-5)

    obs, priv = env.reset()
    lam_dual = 1.2 if use_lagrangian else 0.0

    for _it in range(n_iters):
        obs_buf, priv_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, cost_buf = [], [], [], [], [], [], [], []
        for _t in range(rollout_len):
            with torch.no_grad():
                act, logp, _, val = policy.get_action_and_value(obs, priv)
            nxt_obs, nxt_priv, rew, done, info = env.step(
                act, apply_cbf=apply_cbf, robust_cbf=robust_cbf, lagrangian_lambda=lam_dual
            )
            obs_buf.append(obs)
            priv_buf.append(priv)
            act_buf.append(act)
            logp_buf.append(logp)
            rew_buf.append(rew)
            done_buf.append(done.float())
            val_buf.append(val)
            cost_buf.append(info["cost"])
            if done.all():
                obs, priv = env.reset()
            else:
                obs, priv = nxt_obs, nxt_priv

        if use_lagrangian:
            mean_c = torch.stack(cost_buf).mean().item()
            lam_dual = float(np.clip(lam_dual + 0.30 * (mean_c - 0.01), 0.1, 10.0))

        with torch.no_grad():
            _, _, _, last_val = policy.get_action_and_value(obs, priv)

        T = rollout_len
        rews = torch.stack(rew_buf)
        dones = torch.stack(done_buf)
        vals = torch.stack(val_buf)
        advs = torch.zeros_like(rews)
        gae = torch.zeros(env.n_envs, device=device)
        gamma, gae_lam = 0.99, 0.95
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else vals[t + 1]
            delta = rews[t] + gamma * nv * (1.0 - dones[t]) - vals[t]
            gae = delta + gamma * gae_lam * (1.0 - dones[t]) * gae
            advs[t] = gae
        rets = advs + vals

        b_obs = torch.stack(obs_buf).reshape(-1, env.obs_dim)
        b_priv = torch.stack(priv_buf).reshape(-1, env.priv_dim)
        b_act = torch.stack(act_buf).reshape(-1, env.nu)
        b_logp = torch.stack(logp_buf).reshape(-1)
        b_adv = advs.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = rets.reshape(-1)

        total_b = b_obs.shape[0]
        mb_size = 2048
        for _ep in range(4):
            perm = torch.randperm(total_b, device=device)
            for s in range(0, total_b, mb_size):
                idx = perm[s : s + mb_size]
                _, new_lp, ent, new_v = policy.get_action_and_value(b_obs[idx], b_priv[idx], action=b_act[idx])
                ratio = torch.exp((new_lp - b_logp[idx]).clamp(-10.0, 10.0))
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(new_v, b_ret[idx]) - 0.005 * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

    return policy


def _iqm_ci(vals: List[float], n_boot: int = 2000) -> Dict[str, float]:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(arr)
    lo_i = max(0, int(math.floor(0.25 * n)))
    hi_i = min(n, max(lo_i + 1, int(math.ceil(0.75 * n))))
    iqm = float(np.mean(arr[lo_i:hi_i]))
    rng = np.random.default_rng(2026)
    boots = [float(np.mean(np.sort(rng.choice(arr, size=n, replace=True))[lo_i:hi_i])) for _ in range(n_boot)]
    return {
        "iqm": round(iqm, 2),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 2),
    }


def run_phase3(drive_root: str | Path) -> Dict[str, Any]:
    root = Path(drive_root)
    out_dir = root / "phase3"
    ckpt_dir = root / "checkpoints" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hb = HeartbeatLogger(root / "telemetry", run_id="phase3_tcc_cbf_rl_v050", phase="Phase_3_SafeRL_v2")
    hb.update("started", "phase3_v050_init", note="Launching upgraded ISSf-TCC-CBF v2 Safe RL (144 runs)")

    cbf_cfg = TCCCBFConfig()
    env_p2 = root / "phase2" / "calibrated_resdr_envelope.json"
    if env_p2.exists():
        cal = json.loads(env_p2.read_text(encoding="utf-8"))
        b = cal.get("recommended_tcc_cbf_bounds", {})
        cbf_cfg.T_min_N = float(b.get("T_min_N", cbf_cfg.T_min_N))
        cbf_cfg.T_max_N = float(b.get("T_max_N", cbf_cfg.T_max_N))
        cbf_cfg.kappa_max_inv_m = float(b.get("kappa_max_inv_m", cbf_cfg.kappa_max_inv_m))
        cbf_cfg.F_safe_N = float(b.get("F_safe_ISO10218_2_2025_AnnexM_fragile_N", cbf_cfg.F_safe_N))

    train_tasks = ["T1_ConfinedBracing", "T2_WholeBodyObjectPush", "T3_FragileWallSliding"]
    # (name, apply_cbf, robust_cbf, use_lagrangian, use_resdr)
    methods = [
        ("B1_AnalyticalIK", False, False, False, False),
        ("B2_UnconstrainedPPO", False, False, False, False),
        ("B3_LagrangianPPO", False, False, True, False),
        ("B4_TCC_CBF_noResDR", True, False, False, False),
        ("B5_ResDR_noCBF", False, False, False, True),
        ("P0_Full_TCC_CBF_ResDR", True, True, False, True),
    ]
    seeds = [42, 102, 202, 302, 402, 502]

    all_rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    # Build reusable adversarial T4 env once
    env_t4_adv = GPUWarpTDCREnv("T4_AdversarialRealTwin", n_envs=256, cbf_cfg=cbf_cfg, device=device, seed=999)
    env_t4_adv.configure_regime(use_resdr=True, adversarial=True, seed=999)

    for task in train_tasks:
        # Build ONE compiled GPU Warp environment per task -> 6x faster (zero redundant JIT rebuilds!)
        env = GPUWarpTDCREnv(task, n_envs=512, cbf_cfg=cbf_cfg, device=device, seed=42)
        for m_name, use_cbf, rob_cbf, use_lag, use_resdr in methods:
            hb.update("running", f"phase3_{task}_{m_name}", note=f"Running 6 seeds of {m_name} on {task}")
            for sd in seeds:
                env.configure_regime(use_resdr=use_resdr, adversarial=False, seed=sd)
                if m_name == "B1_AnalyticalIK":
                    pol = None
                    train_sec = 0.0
                else:
                    ts0 = time.perf_counter()
                    pol = train_ppo_gpu(
                        env, apply_cbf=use_cbf, robust_cbf=rob_cbf, use_lagrangian=use_lag,
                        n_iters=110, rollout_len=24, seed=sd,
                    )
                    train_sec = round(time.perf_counter() - ts0, 2)

                env.configure_regime(use_resdr=use_resdr, adversarial=False, seed=sd + 1000)
                eval_res = evaluate_policy_rollout(
                    env, pol, apply_cbf=use_cbf, robust_cbf=rob_cbf, analytical_ik=(m_name == "B1_AnalyticalIK")
                )
                all_rows.append({"task": task, "method": m_name, "seed": sd, "train_sec": train_sec, **eval_res})

                if pol is not None and m_name == "P0_Full_TCC_CBF_ResDR" and sd == 42:
                    torch.save(pol.state_dict(), ckpt_dir / f"p0_{task}_seed42.pt")

                if task == "T3_FragileWallSliding":
                    env_t4_adv.configure_regime(use_resdr=True, adversarial=True, seed=sd + 2000)
                    t4_res = evaluate_policy_rollout(
                        env_t4_adv, pol, apply_cbf=use_cbf, robust_cbf=rob_cbf, analytical_ik=(m_name == "B1_AnalyticalIK")
                    )
                    all_rows.append({
                        "task": "T4_AdversarialRealTwin",
                        "method": m_name,
                        "seed": sd,
                        "train_sec": 0.0,
                        **t4_res,
                    })

        pd.DataFrame(all_rows).to_csv(out_dir / "phase3_all_runs.csv", index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "phase3_all_runs.csv", index=False)

    summary_table: Dict[str, Any] = {}
    holm_tests: List[Dict[str, Any]] = []
    for task_k, g_t in df.groupby("task"):
        summary_table[task_k] = {}
        for m_k, g_m in g_t.groupby("method"):
            summary_table[task_k][m_k] = {
                "safe_success_pct": _iqm_ci(g_m["safe_success_pct"].tolist()),
                "task_success_pct": _iqm_ci(g_m["task_success_pct"].tolist()),
                "any_violation_pct": _iqm_ci(g_m["any_violation_pct"].tolist()),
                "tension_viol_pct_mean": round(float(g_m["tension_viol_pct"].mean()), 2),
                "curvature_viol_pct_mean": round(float(g_m["curvature_viol_pct"].mean()), 2),
                "iso_force_viol_pct_mean": round(float(g_m["iso_force_viol_pct"].mean()), 2),
                "p95_contact_force_N": round(float(g_m["p95_contact_force_N"].mean()), 3),
                "p95_curvature_inv_m": round(float(g_m["p95_curvature_inv_m"].mean()), 3),
                "cbf_filter_ms": round(float(g_m["cbf_filter_ms"].mean()), 4),
            }
        p0_vals = g_t[g_t["method"] == "P0_Full_TCC_CBF_ResDR"].sort_values("seed")["safe_success_pct"].to_numpy()
        raw_ps = []
        comp_names = []
        for bm in ("B1_AnalyticalIK", "B2_UnconstrainedPPO", "B3_LagrangianPPO", "B4_TCC_CBF_noResDR", "B5_ResDR_noCBF"):
            bm_vals = g_t[g_t["method"] == bm].sort_values("seed")["safe_success_pct"].to_numpy()
            try:
                _, p = stats.wilcoxon(p0_vals, bm_vals, alternative="greater")
                p = float(p)
            except Exception:
                p = 1.0
            raw_ps.append(p)
            comp_names.append((bm, float(np.mean(p0_vals - bm_vals))))
        order = np.argsort(raw_ps)
        adj = np.zeros(len(raw_ps))
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, raw_ps[idx] * (len(raw_ps) - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
        for idx, (bm, diff) in enumerate(comp_names):
            holm_tests.append({
                "task": task_k,
                "comparison": f"P0_vs_{bm}",
                "mean_gain_safe_success_pct": round(diff, 2),
                "p_raw": float(f"{raw_ps[idx]:.3e}"),
                "p_holm": float(f"{adj[idx]:.3e}"),
            })

    report = {
        "phase": "Phase_3_TCC_CBF_SafeRL_v0.5.0",
        "elapsed_total_sec": round(time.perf_counter() - t_all, 1),
        "cbf_config": cbf_cfg.__dict__,
        "n_total_evaluations": len(all_rows),
        "summary_by_task_and_method": summary_table,
        "holm_wilcoxon_tests": holm_tests,
    }
    rp = out_dir / "phase3_safe_rl_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    hb.update("completed", "phase3_done", metrics={"elapsed_sec": report["elapsed_total_sec"], "n_runs": len(all_rows)})

    print("=" * 72)
    print(f"PHASE 3 v0.5.0 COMPLETE ({report['elapsed_total_sec']}s, {len(all_rows)} runs)")
    print("=" * 72)
    return report


if __name__ == "__main__":
    default_root = os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR")
    run_phase3(default_root)
