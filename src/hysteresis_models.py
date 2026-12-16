"""Physics-Informed Residual Hysteresis Digital Twin Models (PI-ResTDCR) for Soft & Continuum Robots.

Implements 4 strictly comparable model families for Phase 2 multi-lab real-hardware benchmarks (D1, D2, D3):
- M0_PhysicsNominal: Ridge-regularized polynomial quasi-static backbone mapping (memoryless physics proxy)
- M1_MemorylessMLP:  Deep residual MLP without temporal/hysteresis memory (ablation for hysteresis causality)
- M2_VanillaGRU:     Standard unconstrained recurrent GRU baseline
- M3_PI_ResTDCR:     Proposed Physics-Informed Differentiable Bouc-Wen + Velocity-Sign Gated Residual Twin
                     with passivity-inspired dissipation & Lipschitz smoothness regularization.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableBoucWenLayer(nn.Module):
    """Differentiable discrete-time Bouc-Wen hysteresis operator per actuation channel.

    Discrete update (rate-independent hysteresis):
        z_{t} = z_{t-1} + du_t * (A - gamma * |z_{t-1}|) - beta * |du_t| * z_{t-1}
    clamped smoothly via tanh to enforce bounded dissipative hysteretic memory.
    Multiple parallel play/hysteresis elements per input channel (K=3) capture
    asymmetric tendon-sheath capstan friction and multi-timescale elastomer creep.
    """

    def __init__(self, in_dim: int, n_elements: int = 3) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_elements = n_elements
        # Learnable positive physical parameters via softplus
        self.raw_A = nn.Parameter(torch.linspace(0.5, 2.5, n_elements).repeat(in_dim))
        self.raw_beta = nn.Parameter(torch.linspace(0.4, 3.0, n_elements).repeat(in_dim))
        self.raw_gamma = nn.Parameter(torch.linspace(0.1, 1.0, n_elements).repeat(in_dim))
        self.raw_scale = nn.Parameter(torch.ones(in_dim * n_elements) * 0.5)

    def forward(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute hysteretic state z_seq and finite-difference du_seq.

        Args:
            u: (B, T, in_dim) normalized actuation sequence
        Returns:
            z_seq: (B, T, in_dim * n_elements) Bouc-Wen internal hysteresis states
            du:    (B, T, in_dim) per-step actuation increments
        """
        B, T, D = u.shape
        du = torch.zeros_like(u)
        du[:, 1:, :] = u[:, 1:, :] - u[:, :-1, :]

        # Expand du to (B, T, D * K)
        du_exp = du.repeat_interleave(self.n_elements, dim=-1)
        abs_du = torch.abs(du_exp)

        A = F.softplus(self.raw_A).view(1, -1)
        beta = F.softplus(self.raw_beta).view(1, -1)
        gamma = F.softplus(self.raw_gamma).view(1, -1)
        scale = F.softplus(self.raw_scale).view(1, -1) + 0.1

        z = torch.zeros(B, D * self.n_elements, device=u.device, dtype=u.dtype)
        z_list = []
        for t in range(T):
            du_t = du_exp[:, t, :]
            adu_t = abs_du[:, t, :]
            dz = A * du_t - beta * adu_t * z - gamma * du_t * torch.abs(z)
            # Soft saturation guarantees BIBO stability (passivity envelope)
            z = torch.tanh((z + dz) / scale) * scale
            z_list.append(z)

        z_seq = torch.stack(z_list, dim=1)
        return z_seq, du


class M0PhysicsNominal(nn.Module):
    """M0: Smooth quadratic quasi-static polynomial baseline (zero hysteresis memory)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim * 2, out_dim)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([u, u * u], dim=-1)
        return self.lin(feats)


class M1MemorylessMLP(nn.Module):
    """M1: Deep memoryless residual MLP (ablation: high capacity, zero hysteresis state)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.nom = M0PhysicsNominal(in_dim, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.nom(u) + self.net(u)


class M2VanillaGRU(nn.Module):
    """M2: Standard black-box 2-layer GRU sequence model."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 96) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.05)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(u)
        return self.head(h)


class M3PIResTDCR(nn.Module):
    """M3 (Proposed): Physics-Informed Residual Hysteresis Digital Twin (PI-ResTDCR).

    Combines:
      1. Quasi-static nominal backbone head f_nom(u_t)
      2. Differentiable multi-element Bouc-Wen hysteresis state z_t (rate-independent capstan/creep memory)
      3. Explicit stick-slip directional velocity features [du_t, |du_t|, tanh(20*du_t)]
      4. Residual gated GRU + physics-bounded residual projection head
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_bw_elements: int = 3,
        hidden: int = 96,
    ) -> None:
        super().__init__()
        self.nom = M0PhysicsNominal(in_dim, out_dim)
        self.bw = DifferentiableBoucWenLayer(in_dim, n_elements=n_bw_elements)
        bw_dim = in_dim * n_bw_elements
        # Direct linear Bouc-Wen hysteretic skip path (interpretable physical contribution)
        self.bw_skip = nn.Linear(bw_dim, out_dim)
        # Direction-gated features: [u, du, |du|, sign_smooth(du), z_bw]
        feat_dim = in_dim * 4 + bw_dim
        self.in_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.05)
        self.res_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, out_dim),
        )
        # Learnable residual gate initialized small so nominal physics anchors early training
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward_with_components(self, u: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_bw, du = self.bw(u)
        y_nom = self.nom(u)
        y_bw_lin = self.bw_skip(z_bw)
        sign_smooth = torch.tanh(25.0 * du)
        feats = torch.cat([u, du, torch.abs(du), sign_smooth, z_bw], dim=-1)
        x = self.in_proj(feats)
        h, _ = self.gru(x)
        y_res = self.res_scale * self.res_head(h)
        y_hat = y_nom + y_bw_lin + y_res
        return {
            "y_hat": y_hat,
            "y_nom": y_nom,
            "y_bw_lin": y_bw_lin,
            "y_res": y_res,
            "z_bw": z_bw,
        }

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.forward_with_components(u)["y_hat"]


def compute_physics_regularized_loss(
    model: nn.Module,
    u: torch.Tensor,
    y_true: torch.Tensor,
    lambda_deriv: float = 0.15,
    lambda_res: float = 1e-3,
) -> torch.Tensor:
    """MSE + temporal-derivative consistency (captures dynamic/hysteresis slopes) + residual L2."""
    if isinstance(model, M3PIResTDCR):
        out = model.forward_with_components(u)
        y_hat = out["y_hat"]
        res_pen = torch.mean(out["y_res"] ** 2)
    else:
        y_hat = model(u)
        res_pen = torch.tensor(0.0, device=u.device)

    mse = F.mse_loss(y_hat, y_true)
    if y_true.shape[1] > 1 and lambda_deriv > 0.0:
        dy_hat = y_hat[:, 1:, :] - y_hat[:, :-1, :]
        dy_true = y_true[:, 1:, :] - y_true[:, :-1, :]
        deriv_loss = F.mse_loss(dy_hat, dy_true)
    else:
        deriv_loss = torch.tensor(0.0, device=u.device)
    return mse + lambda_deriv * deriv_loss + lambda_res * res_pen
