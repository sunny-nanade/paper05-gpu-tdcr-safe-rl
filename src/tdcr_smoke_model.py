"""MuJoCo 4.1.0 Tendon-Driven Continuum Robot (TDCR) benchmark model generator.

Generates a mechanics-grounded multi-disk TDCR MJCF featuring:
- Flexible continuum backbone discretized into N elastic universal-joint disks
- 4 radially routed spatial tendons (90 deg apart)
- Optional MuJoCo 4.1.0 multi-turn actuated tendon spools (released Dec 1, 2026)
- Configurable contact obstacle wall for whole-body contact verification
"""
from __future__ import annotations

import math


def build_tdcr_mjcf(
    n_disks: int = 10,
    total_length: float = 0.20,
    tendon_radius: float = 0.012,
    backbone_stiffness: float = 0.45,
    backbone_damping: float = 0.015,
    disk_mass: float = 0.006,
    use_spools: bool = False,
    with_contact_wall: bool = True,
    dt: float = 0.002,
) -> str:
    """Build a valid MuJoCo 4.1.0 MJCF XML string for a 1-segment 4-tendon TDCR."""
    seg_len = total_length / n_disks
    disk_r = tendon_radius + 0.004
    disk_h = 0.0025
    angles = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0]
    t_names = ["t_px", "t_py", "t_nx", "t_ny"]

    # Build nested kinematic chain of continuum disks along +Z
    def _disk_xml(idx: int, indent: str) -> str:
        z_off = seg_len if idx > 1 else seg_len * 0.5
        lines = [
            f'{indent}<body name="disk_{idx}" pos="0 0 {z_off:.6f}">',
            f'{indent}  <inertial pos="0 0 0" mass="{disk_mass:.6f}" diaginertia="1e-6 1e-6 1.5e-6"/>',
            f'{indent}  <joint name="bend_x_{idx}" type="hinge" axis="1 0 0" '
            f'stiffness="{backbone_stiffness:.5f}" damping="{backbone_damping:.5f}" '
            f'armature="1e-5" range="-0.45 0.45"/>',
            f'{indent}  <joint name="bend_y_{idx}" type="hinge" axis="0 1 0" '
            f'stiffness="{backbone_stiffness:.5f}" damping="{backbone_damping:.5f}" '
            f'armature="1e-5" range="-0.45 0.45"/>',
            f'{indent}  <geom name="disk_geom_{idx}" type="cylinder" size="{disk_r:.5f} {disk_h:.5f}" '
            f'rgba="0.20 0.55 0.85 1" friction="0.6 0.01 0.001"/>',
            f'{indent}  <geom name="rod_geom_{idx}" type="capsule" fromto="0 0 {-seg_len*0.48:.6f} 0 0 0" '
            f'size="0.0025" rgba="0.85 0.85 0.88 1" contype="0" conaffinity="0"/>',
        ]
        for tn, ang in zip(t_names, angles):
            sx = tendon_radius * math.cos(ang)
            sy = tendon_radius * math.sin(ang)
            lines.append(
                f'{indent}  <site name="s_{tn}_{idx}" pos="{sx:.6f} {sy:.6f} 0" size="0.0012" rgba="0.95 0.35 0.15 1"/>'
            )
        if idx == n_disks:
            lines.append(f'{indent}  <site name="tip_site" pos="0 0 {disk_h:.6f}" size="0.004" rgba="0.1 0.9 0.2 1"/>')
        else:
            lines.append(_disk_xml(idx + 1, indent + "  "))
        lines.append(f"{indent}</body>")
        return "\n".join(lines)

    base_sites = []
    spool_bodies = []
    for i, (tn, ang) in enumerate(zip(t_names, angles)):
        sx = tendon_radius * math.cos(ang)
        sy = tendon_radius * math.sin(ang)
        base_sites.append(
            f'      <site name="s_{tn}_0" pos="{sx:.6f} {sy:.6f} 0.004" size="0.0015" rgba="0.95 0.35 0.15 1"/>'
        )
        if use_spools:
            # Mount a winch spool drum at the base using MuJoCo 4.1 spatial-tendon spool geometry
            sp_x = (tendon_radius + 0.025) * math.cos(ang)
            sp_y = (tendon_radius + 0.025) * math.sin(ang)
            # Hinge axis tangent to the radial direction so rotation winds the tendon
            ax = -math.sin(ang)
            ay = math.cos(ang)
            spool_bodies.append(
                f'      <body name="spool_{tn}" pos="{sp_x:.6f} {sp_y:.6f} -0.015">\n'
                f'        <inertial pos="0 0 0" mass="0.02" diaginertia="2e-6 2e-6 2e-6"/>\n'
                f'        <joint name="spool_j_{tn}" type="hinge" axis="{ax:.4f} {ay:.4f} 0" damping="0.02" armature="1e-4"/>\n'
                f'        <geom name="spool_drum_{tn}" type="cylinder" size="0.008 0.006" '
                f'zaxis="{ax:.4f} {ay:.4f} 0" rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>\n'
                f'        <site name="spool_anchor_{tn}" pos="0 0 0.008" size="0.0015"/>\n'
                f'      </body>'
            )

    tendons_xml = []
    actuators_xml = []
    for tn in t_names:
        t_lines = [f'    <spatial name="tendon_{tn}" width="0.0008" rgba="0.95 0.3 0.1 1">']
        if use_spools:
            t_lines.append(f'      <site site="spool_anchor_{tn}"/>')
            t_lines.append(f'      <geom geom="spool_drum_{tn}"/>')
        for idx in range(0, n_disks + 1):
            t_lines.append(f'      <site site="s_{tn}_{idx}"/>')
        t_lines.append("    </spatial>")
        tendons_xml.append("\n".join(t_lines))

        if use_spools:
            actuators_xml.append(
                f'    <motor name="act_{tn}" joint="spool_j_{tn}" gear="0.15" ctrllimited="true" ctrlrange="-1.0 1.0"/>'
            )
        else:
            actuators_xml.append(
                f'    <motor name="act_{tn}" tendon="tendon_{tn}" gear="-15.0" ctrllimited="true" ctrlrange="0.0 1.0"/>'
            )

    wall_xml = ""
    if with_contact_wall:
        wall_xml = (
            '    <geom name="contact_wall" type="box" pos="0.065 0 0.12" '
            'size="0.008 0.08 0.10" rgba="0.85 0.25 0.25 0.45" friction="0.4 0.01 0.001"/>'
        )

    xml = f"""<mujoco model="tdcr_phase0_v41">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" cone="elliptic" iterations="40"/>
  <worldbody>
    <light pos="0.3 -0.4 0.6" dir="-0.3 0.4 -0.6"/>
    <geom name="floor" type="plane" size="1 1 0.05" pos="0 0 -0.05" rgba="0.9 0.9 0.92 1"/>
{wall_xml}
    <body name="tdcr_base" pos="0 0 0">
      <geom name="base_plate" type="cylinder" size="0.045 0.004" rgba="0.25 0.25 0.30 1"/>
{chr(10).join(base_sites)}
{chr(10).join(spool_bodies)}
{_disk_xml(1, '      ')}
    </body>
  </worldbody>
  <tendon>
{chr(10).join(tendons_xml)}
  </tendon>
  <actuator>
{chr(10).join(actuators_xml)}
  </actuator>
  <sensor>
    <framepos name="tip_pos" objtype="site" objname="tip_site"/>
  </sensor>
</mujoco>
"""
    return xml
