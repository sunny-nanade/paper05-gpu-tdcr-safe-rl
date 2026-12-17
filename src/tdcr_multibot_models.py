"""Parametric Multi-Segment Tendon-Driven Continuum Robot (TDCR) MJCF Generator for MuJoCo 4.1.0.

Supports:
- 1-segment (4 tendons) and 3-segment (9 tendons, 120 deg staggered routing) continuum arms
- Variable-stiffness tapered backbone EI(s) for Phase 4 3D-printable TPU/Spring-Steel co-design
- Selectable disk contact primitive ('cylinder', 'capsule', 'sphere') for ASME V&V 10 MULTICCD contact audit
- Selectable contact cone ('elliptic', 'pyramidal'), solver ('Newton', 'CG'), integrator ('implicitfast', 'Euler', 'RK4')
- Optional MuJoCo 4.1.0 multi-turn actuated tendon spools
- Configurable contact environments (wall, confined 3D tunnel, coiling payload cylinder, fragile curved boundary)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass
class TDCRSpec:
    n_segments: int = 3
    disks_per_segment: int = 6
    segment_lengths: List[float] = field(default_factory=lambda: [0.10, 0.10, 0.10])
    tendons_per_segment: int = 3  # 3 tendons x 3 segments = 9 tendons (or 4 for 1-segment)
    tendon_radii: List[float] = field(default_factory=lambda: [0.012, 0.011, 0.010])
    # Bending stiffness per joint (Nm/rad) per segment — tapered for variable-stiffness co-design
    segment_stiffness: List[float] = field(default_factory=lambda: [0.85, 0.55, 0.35])
    segment_damping: List[float] = field(default_factory=lambda: [0.025, 0.018, 0.012])
    disk_mass: float = 0.005
    contact_geom: str = "cylinder"  # 'cylinder' | 'capsule' | 'sphere'
    cone: str = "elliptic"  # 'elliptic' | 'pyramidal'
    solver: str = "Newton"  # 'Newton' | 'CG'
    integrator: str = "implicitfast"  # 'implicitfast' | 'Euler' | 'RK4'
    dt: float = 0.002
    iterations: int = 40
    use_spools: bool = False
    spool_turns: float = 2.0
    tendon_gear: float = -20.0
    env_mode: str = "wall"  # 'free' | 'wall' | 'tunnel' | 'coiling' | 'fragile_slide'


def _disk_geom_xml(idx: int, geom_type: str, disk_r: float, disk_h: float, seg_idx: int) -> str:
    palette = [
        "0.16 0.45 0.78 1",
        "0.18 0.68 0.62 1",
        "0.92 0.52 0.18 1",
    ]
    rgba = palette[seg_idx % len(palette)]
    if geom_type == "cylinder":
        return (
            f'<geom name="disk_geom_{idx}" type="cylinder" size="{disk_r:.5f} {disk_h:.5f}" '
            f'rgba="{rgba}" friction="0.6 0.01 0.001"/>'
        )
    if geom_type == "capsule":
        # Horizontal capsule spanning disk diameter (multi-contact friendly in Warp CCD)
        half_len = max(disk_r - disk_h, 0.002)
        return (
            f'<geom name="disk_geom_{idx}" type="capsule" fromto="{-half_len:.5f} 0 0 {half_len:.5f} 0 0" '
            f'size="{disk_h * 1.4:.5f}" rgba="{rgba}" friction="0.6 0.01 0.001"/>'
        )
    if geom_type == "sphere":
        # Non-self-overlapping sphere radius bounded safely below half inter-disk spacing
        sph_r = min(disk_r * 0.50, 0.0075)
        return (
            f'<geom name="disk_geom_{idx}" type="sphere" size="{sph_r:.5f}" '
            f'rgba="{rgba}" friction="0.6 0.01 0.001"/>'
        )
    raise ValueError(f"Unsupported contact_geom: {geom_type}")


def build_parametric_tdcr_mjcf(spec: TDCRSpec) -> str:
    """Build parametric 1-segment or multi-segment TDCR MJCF XML."""
    n_seg = spec.n_segments
    d_per_seg = spec.disks_per_segment
    total_disks = n_seg * d_per_seg

    # Ensure per-segment arrays match n_seg
    seg_lens = (spec.segment_lengths + [spec.segment_lengths[-1]] * n_seg)[:n_seg]
    seg_radii = (spec.tendon_radii + [spec.tendon_radii[-1]] * n_seg)[:n_seg]
    seg_k = (spec.segment_stiffness + [spec.segment_stiffness[-1]] * n_seg)[:n_seg]
    seg_c = (spec.segment_damping + [spec.segment_damping[-1]] * n_seg)[:n_seg]

    # Define tendon routing descriptors: (name, termination_disk_idx, angle_rad, seg_owner)
    tendon_defs = []
    for s in range(n_seg):
        term_disk = (s + 1) * d_per_seg
        # Stagger tendon azimuths slightly per segment to avoid co-linear site overlap
        phase_offset = (s * math.pi / (spec.tendons_per_segment * max(n_seg, 1))) if n_seg > 1 else 0.0
        for j in range(spec.tendons_per_segment):
            ang = phase_offset + (2.0 * math.pi * j) / spec.tendons_per_segment
            tendon_defs.append((f"t_s{s+1}_{j+1}", term_disk, ang, s))

    disk_h = 0.0025

    def _build_body(disk_idx: int, indent: str) -> str:
        s = (disk_idx - 1) // d_per_seg
        dz = seg_lens[s] / d_per_seg
        z_off = dz if disk_idx > 1 else dz * 0.5
        r_t = seg_radii[s]
        disk_r = r_t + 0.004
        k_j = seg_k[s]
        c_j = seg_c[s]

        lines = [
            f'{indent}<body name="disk_{disk_idx}" pos="0 0 {z_off:.6f}">',
            f'{indent}  <inertial pos="0 0 0" mass="{spec.disk_mass:.6f}" diaginertia="4e-6 4e-6 6e-6"/>',
            f'{indent}  <joint name="bx_{disk_idx}" type="hinge" axis="1 0 0" '
            f'stiffness="{k_j:.5f}" damping="{c_j:.5f}" armature="2e-4" range="-0.55 0.55"/>',
            f'{indent}  <joint name="by_{disk_idx}" type="hinge" axis="0 1 0" '
            f'stiffness="{k_j:.5f}" damping="{c_j:.5f}" armature="2e-4" range="-0.55 0.55"/>',
            f'{indent}  {_disk_geom_xml(disk_idx, spec.contact_geom, disk_r, disk_h, s)}',
            f'{indent}  <geom name="rod_{disk_idx}" type="capsule" fromto="0 0 {-dz*0.48:.6f} 0 0 0" '
            f'size="0.0022" rgba="0.82 0.84 0.88 1" contype="0" conaffinity="0"/>',
        ]
        # Add routing sites for every tendon passing through or terminating at disk_idx
        for t_name, term_disk, ang, _owner in tendon_defs:
            if disk_idx <= term_disk:
                sx = r_t * math.cos(ang)
                sy = r_t * math.sin(ang)
                lines.append(
                    f'{indent}  <site name="s_{t_name}_{disk_idx}" pos="{sx:.6f} {sy:.6f} 0" '
                    f'size="0.0010" rgba="0.95 0.30 0.15 1"/>'
                )
        if disk_idx == total_disks:
            lines.append(f'{indent}  <site name="tip_site" pos="0 0 {disk_h:.6f}" size="0.004" rgba="0.1 0.9 0.2 1"/>')
        else:
            lines.append(_build_body(disk_idx + 1, indent + "  "))
        lines.append(f"{indent}</body>")
        return "\n".join(lines)

    base_sites = []
    spool_bodies = []
    tendons_xml = []
    actuators_xml = []

    for t_name, term_disk, ang, owner in tendon_defs:
        r0 = seg_radii[0]
        sx, sy = r0 * math.cos(ang), r0 * math.sin(ang)
        base_sites.append(
            f'      <site name="s_{t_name}_0" pos="{sx:.6f} {sy:.6f} 0.004" size="0.0012" rgba="0.95 0.3 0.15 1"/>'
        )
        t_lines = [f'    <spatial name="{t_name}" width="0.0007" rgba="0.95 0.3 0.1 1">']
        if spec.use_spools:
            sp_r = r0 + 0.024 + 0.010 * owner
            sp_x, sp_y = sp_r * math.cos(ang), sp_r * math.sin(ang)
            ax, ay = -math.sin(ang), math.cos(ang)
            spool_bodies.append(
                f'      <body name="spool_{t_name}" pos="{sp_x:.6f} {sp_y:.6f} -0.015">\n'
                f'        <inertial pos="0 0 0" mass="0.02" diaginertia="2e-6 2e-6 2e-6"/>\n'
                f'        <joint name="sj_{t_name}" type="hinge" axis="{ax:.4f} {ay:.4f} 0" damping="0.02" armature="1e-4"/>\n'
                f'        <geom name="sd_{t_name}" type="cylinder" size="0.008 0.005" '
                f'zaxis="{ax:.4f} {ay:.4f} 0" rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>\n'
                f'        <site name="sa_{t_name}" pos="0 0 0.008" size="0.0012"/>\n'
                f'      </body>'
            )
            t_lines.append(f'      <site site="sa_{t_name}"/>')
            t_lines.append(f'      <geom geom="sd_{t_name}"/>')
            actuators_xml.append(
                f'    <motor name="act_{t_name}" joint="sj_{t_name}" gear="0.20" ctrllimited="true" ctrlrange="-1.0 1.0"/>'
            )
        else:
            actuators_xml.append(
                f'    <motor name="act_{t_name}" tendon="{t_name}" gear="{spec.tendon_gear:.3f}" '
                f'ctrllimited="true" ctrlrange="0.0 1.0"/>'
            )
        for d_idx in range(0, term_disk + 1):
            t_lines.append(f'      <site site="s_{t_name}_{d_idx}"/>')
        t_lines.append("    </spatial>")
        tendons_xml.append("\n".join(t_lines))

    # Environment obstacles / tasks
    total_len = sum(seg_lens)
    env_xml = ""
    if spec.env_mode == "wall":
        env_xml = (
            f'    <geom name="contact_wall" type="box" pos="0.055 0 {total_len*0.58:.4f}" '
            f'size="0.008 0.09 {total_len*0.45:.4f}" rgba="0.85 0.25 0.25 0.45" friction="0.45 0.01 0.001"/>'
        )
    elif spec.env_mode == "tunnel":
        # Tortuous 3D bracing pillars + confined walls
        env_xml = (
            f'    <geom name="pillar_1" type="cylinder" pos="0.042 0.018 {total_len*0.38:.4f}" '
            f'size="0.018 {total_len*0.25:.4f}" euler="1.5708 0 0" rgba="0.75 0.30 0.25 0.7" friction="0.55 0.01 0.001"/>\n'
            f'    <geom name="pillar_2" type="cylinder" pos="-0.038 -0.015 {total_len*0.68:.4f}" '
            f'size="0.018 {total_len*0.25:.4f}" euler="1.5708 0 0" rgba="0.75 0.30 0.25 0.7" friction="0.55 0.01 0.001"/>\n'
            f'    <geom name="wall_left" type="box" pos="-0.095 0 {total_len*0.55:.4f}" '
            f'size="0.008 0.12 {total_len*0.55:.4f}" rgba="0.55 0.55 0.65 0.35" friction="0.4 0.01 0.001"/>\n'
            f'    <geom name="wall_right" type="box" pos="0.095 0 {total_len*0.55:.4f}" '
            f'size="0.008 0.12 {total_len*0.55:.4f}" rgba="0.55 0.55 0.65 0.35" friction="0.4 0.01 0.001"/>'
        )
    elif spec.env_mode == "coiling":
        # Whole-body contact-rich manipulation: sliding puck on horizontal workspace table (zero initial arm overlap!)
        # Table spans x in [0.088, 0.248], top at z=0.201; tall puck spans z in [0.201, 0.265] at x=0.104 (left edge 0.082)
        env_xml = (
            f'    <geom name="work_table" type="box" pos="0.168 0 0.195" '
            f'size="0.080 0.120 0.006" rgba="0.45 0.48 0.55 0.45" friction="0.18 0.005 0.001"/>\n'
            f'    <body name="payload_obj" pos="0.104 0 0.233">\n'
            f'      <freejoint name="payload_free"/>\n'
            f'      <inertial pos="0 0 0" mass="0.022" diaginertia="1e-5 1e-5 1e-5"/>\n'
            f'      <geom name="payload_geom" type="cylinder" size="0.022 0.032" '
            f'rgba="0.95 0.75 0.15 1" friction="0.20 0.005 0.001"/>\n'
            f'    </body>'
        )
    elif spec.env_mode == "fragile_slide":
        # Vertical compliant fragile inspection boundary (ISO 10218-2:2025 Annex M force-limited sliding)
        # Inner surface at x=0.064; compliant solref lets disks smoothly register 2-15 N normal force
        env_xml = (
            f'    <geom name="fragile_wall" type="box" pos="0.072 0 {total_len*0.58:.4f}" '
            f'size="0.008 0.11 {total_len*0.48:.4f}" solref="0.020 1.0" '
            f'rgba="0.20 0.78 0.45 0.45" friction="0.30 0.01 0.001"/>'
        )

    xml = f"""<mujoco model="tdcr_{n_seg}seg_{spec.contact_geom}_{spec.env_mode}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{spec.dt:.6f}" gravity="0 0 -9.81" integrator="{spec.integrator}" solver="{spec.solver}" cone="{spec.cone}" iterations="{spec.iterations}"/>
  <worldbody>
    <light pos="0.35 -0.45 0.70" dir="-0.35 0.45 -0.70"/>
    <geom name="floor" type="plane" size="1 1 0.05" pos="0 0 -0.05" rgba="0.92 0.92 0.94 1"/>
{env_xml}
    <body name="tdcr_base" pos="0 0 0">
      <geom name="base_plate" type="cylinder" size="0.048 0.004" rgba="0.25 0.25 0.30 1"/>
{chr(10).join(base_sites)}
{chr(10).join(spool_bodies)}
{_build_body(1, '      ')}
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
