"""Programmatic MJCF generator for the Arctic Winter Forest Trail & Multi-Drone Gauntlet.

Builds a natural, atmospheric 1920x1080 offscreen-ready MuJoCo winter scene featuring:
  - Up to 3 non-colliding Skydio X2 quadrotors (MuJoCo Menagerie mesh & dynamics):
      1. 'tabpfn'   (Cyan hero drone — powered by TabPFN-4)
      2. 'pid'      (Amber classical SE(3) geometric controller baseline)
      3. 'mlp'      (Crimson neural Mean-BC baseline)
  - Each drone carries an articulated 2-link cable-slung Christmas gift parcel (0.28 kg).
  - Natural snow-dusted evergreen pine trees & warm glowing vintage wrought-iron streetlamps
    lining a twilight winter forest corridor (preserving exact collision cylinders in group 0
    for deterministic physics & LiDAR raycasting), leading to Elf Pine's grand Christmas tree.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

DEFAULT_DRONE_SPECS = (
    {
        "name": "tabpfn",
        "contype": 2,
        "group": 1,
        "ring_rgba": "0.05 0.92 1.00 0.95",
        "parcel_rgba": "0.88 0.12 0.18 1.0",
        "ribbon_rgba": "1.00 0.84 0.18 1.0",
        "mesh_tint": "1.0 1.0 1.0 1.0",
    },
    {
        "name": "pid",
        "contype": 4,
        "group": 2,
        "ring_rgba": "1.00 0.62 0.08 0.88",
        "parcel_rgba": "0.85 0.48 0.10 0.88",
        "ribbon_rgba": "0.95 0.85 0.55 0.88",
        "mesh_tint": "1.0 0.82 0.60 0.88",
    },
    {
        "name": "mlp",
        "contype": 8,
        "group": 2,
        "ring_rgba": "1.00 0.18 0.32 0.85",
        "parcel_rgba": "0.65 0.12 0.28 0.85",
        "ribbon_rgba": "0.90 0.55 0.65 0.85",
        "mesh_tint": "1.0 0.65 0.72 0.85",
    },
)

# Obstacle definitions: (name, x, y, collision_radius, half_height)
# Outer flanking obstacles become vintage streetlamps; trail obstacles become snow-covered pine trees!
CANYON_PILLARS = (
    ("pillar_bimodal_center", 4.50, 0.00, 0.46, 1.85),
    ("pillar_gate1_left", 4.50, 2.25, 0.38, 2.10),
    ("pillar_gate1_right", 4.50, -2.25, 0.38, 2.10),
    ("pillar_strike_left", 8.80, 1.48, 0.42, 2.00),
    ("pillar_strike_right", 8.80, -1.48, 0.42, 2.00),
    ("pillar_blackout_center_left", 11.50, 0.85, 0.36, 1.80),
    ("pillar_blackout_far_right", 11.50, -1.75, 0.38, 1.95),
)

STREETLAMP_OBSTACLE_NAMES: set[str] = set()

LANDING_PAD_POS = (14.50, 0.00, 0.04)
START_POS = (0.00, 0.00, 1.15)


def _ensure_pine_meshes(assets_dir: Path) -> None:
    """Generate crisp low-poly fluted conical Alpine fir bough & snow-mantle .obj meshes if not present."""
    bough_path = assets_dir / "pine_bough.obj"
    snow_path = assets_dir / "pine_snowcap.obj"

    n_pts = 24  # 12 branch tips alternating with 12 inner flutes for natural conifer silhouette!
    verts = [(0.0, 0.0, 0.68), (0.0, 0.0, -0.10)]
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        is_tip = (i % 2) == 0
        r = 1.00 if is_tip else 0.78
        z = -0.28 if is_tip else -0.16
        verts.append((r * math.cos(ang), r * math.sin(ang), z))

    lines = ["# Low-poly fluted Alpine fir bough cone"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
    for i in range(n_pts):
        i_curr = 3 + i
        i_next = 3 + ((i + 1) % n_pts)
        lines.append(f"f 1 {i_curr} {i_next}")
        lines.append(f"f 2 {i_next} {i_curr}")
    bough_path.write_text("\n".join(lines) + "\n")

    s_verts = [(0.0, 0.0, 0.71), (0.0, 0.0, 0.05)]
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        is_tip = (i % 2) == 0
        r = 0.84 if is_tip else 0.66
        z = -0.06 if is_tip else 0.04
        s_verts.append((r * math.cos(ang), r * math.sin(ang), z))

    s_lines = ["# Conical snow mantle for Alpine fir bough"]
    for vx, vy, vz in s_verts:
        s_lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
    for i in range(n_pts):
        i_curr = 3 + i
        i_next = 3 + ((i + 1) % n_pts)
        s_lines.append(f"f 1 {i_curr} {i_next}")
        s_lines.append(f"f 2 {i_next} {i_curr}")
    snow_path.write_text("\n".join(s_lines) + "\n")


def get_assets_dir() -> Path:
    """Resolve the vendored MuJoCo Menagerie Skydio X2 assets directory."""
    repo_root = Path(__file__).resolve().parents[3]
    assets_dir = repo_root / "assets" / "skydio_x2" / "assets"
    if not assets_dir.exists():
        raise FileNotFoundError(f"Skydio X2 assets directory not found at {assets_dir}")
    _ensure_pine_meshes(assets_dir)
    return assets_dir


def _build_pine_tree_visual_xml(tag: str, px: float, py: float, base_r: float, total_h: float) -> str:
    """Build natural fluted conical evergreen fir tree with conical snow mantles on each bough tier."""
    r0 = base_r * 1.18
    tiers = [
        (0.76, r0 * 1.00, 0.85, 0.0),
        (1.26, r0 * 0.84, 0.80, 15.0),
        (1.74, r0 * 0.68, 0.74, 7.0),
        (2.18, r0 * 0.52, 0.68, 22.0),
        (2.58, r0 * 0.36, 0.62, 11.0),
    ]
    scale_h = total_h / 3.00
    parts = [
        f'<geom name="{tag}_snowmound" type="ellipsoid" size="{r0 * 0.92:.3f} {r0 * 0.92:.3f} 0.070" '
        f'pos="{px:.3f} {py:.3f} 0.025" material="fresh_snow" contype="0" conaffinity="0" group="0"/>',
        f'<geom name="{tag}_trunk" type="cylinder" size="{max(base_r * 0.20, 0.075):.3f} {0.52 * scale_h:.3f}" '
        f'pos="{px:.3f} {py:.3f} {0.52 * scale_h:.3f}" material="pine_bark" contype="0" conaffinity="0" group="0"/>',
    ]
    for idx, (zc, r_xy, hz, yaw) in enumerate(tiers):
        z = zc * scale_h
        mat = "pine_needle_dark" if (idx % 2 == 0) else "pine_needle_mid"
        half_rad = math.radians(yaw * 0.5)
        qw, qz = math.cos(half_rad), math.sin(half_rad)
        parts.append(
            f'<geom name="{tag}_bough_{idx}" type="mesh" mesh="{tag}_bough_m{idx}" '
            f'pos="{px:.3f} {py:.3f} {z:.3f}" quat="{qw:.4f} 0 0 {qz:.4f}" '
            f'material="{mat}" contype="0" conaffinity="0" group="0"/>'
        )
        parts.append(
            f'<geom name="{tag}_snowcap_{idx}" type="mesh" mesh="{tag}_snow_m{idx}" '
            f'pos="{px:.3f} {py:.3f} {z:.3f}" quat="{qw:.4f} 0 0 {qz:.4f}" '
            f'material="fresh_snow" contype="0" conaffinity="0" group="0"/>'
        )
    return "\n    ".join(parts)


def _build_pine_tree_mesh_assets_xml(tag: str, base_r: float, total_h: float) -> str:
    """Declare scaled mesh assets for a specific fir tree's 5 conical tiers."""
    r0 = base_r * 1.18
    tiers = [
        (r0 * 1.00, 0.85),
        (r0 * 0.84, 0.80),
        (r0 * 0.68, 0.74),
        (r0 * 0.52, 0.68),
        (r0 * 0.36, 0.62),
    ]
    scale_h = total_h / 3.00
    out = []
    for idx, (r_xy, hz) in enumerate(tiers):
        h = hz * scale_h
        out.append(f'<mesh name="{tag}_bough_m{idx}" file="pine_bough.obj" scale="{r_xy:.4f} {r_xy:.4f} {h:.4f}"/>')
        out.append(f'<mesh name="{tag}_snow_m{idx}" file="pine_snowcap.obj" scale="{r_xy:.4f} {r_xy:.4f} {h:.4f}"/>')
    return "\n    ".join(out)


def _build_streetlamp_visual_xml(tag: str, px: float, py: float, arm_sign: float = -1.0) -> str:
    """Build a charming vintage wrought-iron winter streetlamp with glowing warm lantern & snow cap."""
    arm_y = py + arm_sign * 0.24
    return f"""
    <light name="{tag}_warm_glow" pos="{px:.3f} {arm_y:.3f} 2.32" dir="0 0 -1"
           diffuse="0.62 0.46 0.20" attenuation="1.0 0.26 0.09" castshadow="false"/>
    <geom name="{tag}_snowbase" type="ellipsoid" size="0.34 0.34 0.065" pos="{px:.3f} {py:.3f} 0.025"
          material="fresh_snow" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_pedestal" type="cylinder" size="0.13 0.22" pos="{px:.3f} {py:.3f} 0.22"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_collar" type="cylinder" size="0.095 0.16" pos="{px:.3f} {py:.3f} 0.54"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_pole" type="cylinder" size="0.048 1.05" pos="{px:.3f} {py:.3f} 1.55"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_arm" type="capsule" fromto="{px:.3f} {py:.3f} 2.52 {px:.3f} {arm_y:.3f} 2.52" size="0.032"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_brace" type="capsule" fromto="{px:.3f} {py:.3f} 2.28 {px:.3f} {py + arm_sign * 0.16:.3f} 2.50" size="0.020"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_lantern_cap" type="ellipsoid" size="0.14 0.14 0.055" pos="{px:.3f} {arm_y:.3f} 2.48"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_lantern_snow" type="ellipsoid" size="0.12 0.12 0.040" pos="{px:.3f} {arm_y:.3f} 2.52"
          material="fresh_snow" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_lantern_glass" type="box" size="0.088 0.088 0.115" pos="{px:.3f} {arm_y:.3f} 2.33"
          material="lantern_amber" contype="0" conaffinity="0" group="0"/>
    <geom name="{tag}_lantern_bottom" type="cylinder" size="0.095 0.022" pos="{px:.3f} {arm_y:.3f} 2.20"
          material="wrought_iron" contype="0" conaffinity="0" group="0"/>"""


def _build_drone_xml(spec: dict, start_pos: tuple[float, float, float]) -> tuple[str, str, str]:
    """Return (body_xml, actuator_xml, sensor_xml) for one cable-slung Skydio X2."""
    p = spec["name"]
    contype = spec["contype"]
    grp = spec["group"]
    sx, sy, sz = start_pos

    body_xml = f"""
    <body name="{p}_x2" pos="{sx:.3f} {sy:.3f} {sz:.3f}">
      <freejoint name="{p}_root"/>
      <camera name="{p}_chase" pos="-1.55 0.0 0.62" xyaxes="0 -1 0 0.32 0 0.95" mode="trackcom"/>
      <camera name="{p}_fpv" pos="0.16 0.0 0.07" xyaxes="0 -1 0 0.12 0 0.99"/>
      <site name="{p}_imu" pos="0 0 0.02" group="5"/>

      <!-- Menagerie Skydio X2 visual mesh + sleek LED identification beacons -->
      <geom name="{p}_mesh" material="{p}_mat" mesh="X2_lowpoly" type="mesh"
            quat="0 0 1 1" contype="0" conaffinity="0" group="{grp}" mass="0"/>
      <geom name="{p}_halo" type="sphere" size="0.026" pos="-0.06 0 0.092"
            rgba="{spec['ring_rgba']}" contype="0" conaffinity="0" group="{grp}" mass="0"/>
      <geom name="{p}_nose_led" type="box" size="0.014 0.038 0.008" pos="0.09 0 0.068"
            rgba="{spec['ring_rgba']}" contype="0" conaffinity="0" group="{grp}" mass="0"/>

      <!-- Menagerie Skydio X2 physical collision & inertia geoms (1.325 kg total airframe) -->
      <geom name="{p}_col1" type="box" size=".06 .027 .02" pos=".04 0 .02"
            contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0" mass="0"/>
      <geom name="{p}_col2" type="box" size=".06 .027 .02" pos=".04 0 .06"
            contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0" mass="0"/>
      <geom name="{p}_col3" type="box" size=".05 .027 .02" pos="-.07 0 .065"
            contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0" mass="0"/>
      <geom name="{p}_col4" type="box" size=".023 .017 .01" pos="-.137 .008 .065" quat="1 0 0 1"
            contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0" mass="0"/>

      <geom name="{p}_rotor1" type="ellipsoid" size=".13 .13 .01" pos="-.14 -.18 .05"
            mass=".25" contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0"/>
      <geom name="{p}_rotor2" type="ellipsoid" size=".13 .13 .01" pos="-.14 .18 .05"
            mass=".25" contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0"/>
      <geom name="{p}_rotor3" type="ellipsoid" size=".13 .13 .01" pos=".14 .18 .08"
            mass=".25" contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0"/>
      <geom name="{p}_rotor4" type="ellipsoid" size=".13 .13 .01" pos=".14 -.18 .08"
            mass=".25" contype="{contype}" conaffinity="1" group="3" rgba="0 0 0 0"/>
      <geom name="{p}_core_mass" type="ellipsoid" size=".16 .04 .02" pos="0 0 0.02"
            mass=".325" contype="0" conaffinity="0" group="3" rgba="0 0 0 0"/>

      <site name="{p}_thrust1" pos="-.14 -.18 .05" group="5"/>
      <site name="{p}_thrust2" pos="-.14 .18 .05" group="5"/>
      <site name="{p}_thrust3" pos=".14 .18 .08" group="5"/>
      <site name="{p}_thrust4" pos=".14 -.18 .08" group="5"/>
      <site name="{p}_lidar_origin" pos="0.18 0.0 0.05" group="5"/>

      <!-- 2-segment physical cable tether + 0.28 kg Christmas parcel -->
      <body name="{p}_cable_upper" pos="0 0 -0.015">
        <joint name="{p}_tether_top_x" type="hinge" axis="1 0 0" damping="0.015" armature="0.0015"/>
        <joint name="{p}_tether_top_y" type="hinge" axis="0 1 0" damping="0.015" armature="0.0015"/>
        <geom name="{p}_tether_geom1" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.0045"
              rgba="0.82 0.88 0.95 0.9" mass="0.015" contype="0" conaffinity="0" group="{grp}"/>
        <body name="{p}_parcel" pos="0 0 -0.15">
          <joint name="{p}_tether_mid_x" type="hinge" axis="1 0 0" damping="0.010" armature="0.0015"/>
          <joint name="{p}_tether_mid_y" type="hinge" axis="0 1 0" damping="0.010" armature="0.0015"/>
          <geom name="{p}_tether_geom2" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.0045"
                rgba="0.82 0.88 0.95 0.9" mass="0.015" contype="0" conaffinity="0" group="{grp}"/>
          <site name="{p}_parcel_site" pos="0 0 -0.19" group="5"/>
          <geom name="{p}_gift_box" type="box" size="0.058 0.058 0.052" pos="0 0 -0.19"
                rgba="{spec['parcel_rgba']}" mass="0.250" friction="0.6 0.01 0.005"
                contype="{contype}" conaffinity="1" group="{grp}"/>
          <geom name="{p}_ribbon_x" type="box" size="0.060 0.012 0.054" pos="0 0 -0.19"
                rgba="{spec['ribbon_rgba']}" mass="0" contype="0" conaffinity="0" group="{grp}"/>
          <geom name="{p}_ribbon_y" type="box" size="0.012 0.060 0.054" pos="0 0 -0.19"
                rgba="{spec['ribbon_rgba']}" mass="0" contype="0" conaffinity="0" group="{grp}"/>
        </body>
      </body>
    </body>
    """

    actuator_xml = f"""
    <motor name="{p}_thrust1" site="{p}_thrust1" ctrlrange="0 13" gear="0 0 1 0 0 -0.0201"/>
    <motor name="{p}_thrust2" site="{p}_thrust2" ctrlrange="0 13" gear="0 0 1 0 0  0.0201"/>
    <motor name="{p}_thrust3" site="{p}_thrust3" ctrlrange="0 13" gear="0 0 1 0 0 -0.0201"/>
    <motor name="{p}_thrust4" site="{p}_thrust4" ctrlrange="0 13" gear="0 0 1 0 0  0.0201"/>
    """

    sensor_xml = f"""
    <gyro name="{p}_gyro" site="{p}_imu"/>
    <accelerometer name="{p}_acc" site="{p}_imu"/>
    <framequat name="{p}_quat" objtype="site" objname="{p}_imu"/>
    <framepos name="{p}_pos" objtype="site" objname="{p}_imu"/>
    <framelinvel name="{p}_vel" objtype="site" objname="{p}_imu"/>
    <framepos name="{p}_parcel_pos" objtype="site" objname="{p}_parcel_site"/>
    <framelinvel name="{p}_parcel_vel" objtype="site" objname="{p}_parcel_site"/>
    """
    return body_xml, actuator_xml, sensor_xml


def build_canyon_xml(
    drone_names: Sequence[str] = ("tabpfn",),
    timestep: float = 0.005,
) -> str:
    """Build complete MJCF XML string for the Winter Forest & Streetlamp Trail environment."""
    assets_dir = get_assets_dir().as_posix()
    selected_specs = [s for s in DEFAULT_DRONE_SPECS if s["name"] in drone_names]
    if not selected_specs:
        raise ValueError(f"Unknown drone_names={drone_names}")

    materials_xml = []
    bodies_xml = []
    actuators_xml = []
    sensors_xml = []

    for spec in selected_specs:
        p = spec["name"]
        materials_xml.append(
            f'<material name="{p}_mat" texture="x2_tex" rgba="{spec["mesh_tint"]}" specular="0.35" shininess="0.4"/>'
        )
        b_xml, a_xml, s_xml = _build_drone_xml(spec, START_POS)
        bodies_xml.append(b_xml)
        actuators_xml.append(a_xml)
        sensors_xml.append(s_xml)

    # 1. Exact invisible group-0 collision & LiDAR proxy cylinders + natural Conical Fir Trees & Streetlamps!
    tree_mesh_assets = []
    obstacles_xml = []
    for name, px, py, radius, hhalf in CANYON_PILLARS:
        obstacles_xml.append(
            f'<geom name="{name}" type="cylinder" size="{radius:.3f} {hhalf:.3f}" pos="{px:.3f} {py:.3f} {hhalf:.3f}" '
            f'rgba="0 0 0 0" contype="1" conaffinity="1" group="0" friction="0.08 0.005 0.001"/>'
        )
        if name in STREETLAMP_OBSTACLE_NAMES:
            arm_dir = -1.0 if py > 0 else 1.0
            obstacles_xml.append(_build_streetlamp_visual_xml(f"{name}_lamp", px, py, arm_sign=arm_dir))
        else:
            th = 2.0 * hhalf * 0.88
            tree_mesh_assets.append(_build_pine_tree_mesh_assets_xml(f"{name}_tree", base_r=radius, total_h=th))
            obstacles_xml.append(_build_pine_tree_visual_xml(f"{name}_tree", px, py, base_r=radius, total_h=th))

    # 2. Natural snowy forest boundary: invisible collision bounds + background snowy fir woods & warm streetlamps!
    walls_xml = []
    for idx, wx in enumerate(range(-1, 18, 2)):
        offset = 0.18 if (idx % 2 == 0) else -0.14
        height = 2.6 + 0.35 * (idx % 3)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            wy = sign * (3.15 + offset)
            walls_xml.append(
                f'<geom name="wall_{side}_{idx}" type="box" size="1.08 0.45 {height:.2f}" '
                f'pos="{wx:.2f} {wy:.2f} {height:.2f}" rgba="0 0 0 0" '
                f'contype="1" conaffinity="1" group="0" friction="0.15 0.01 0.002"/>'
            )
            walls_xml.append(
                f'<geom name="snowbank_{side}_{idx}" type="ellipsoid" size="1.35 0.85 0.30" '
                f'pos="{wx:.2f} {sign * 3.15:.2f} 0.06" material="snow_ground_bank" contype="0" conaffinity="0" group="0"/>'
            )
            tree_y = sign * (3.30 + (0.28 if idx % 2 == 0 else -0.10))
            tree_h = 2.75 + 0.40 * ((idx + (0 if side == "left" else 1)) % 3)
            t_tag = f"forest_{side}_{idx}"
            tree_mesh_assets.append(_build_pine_tree_mesh_assets_xml(t_tag, base_r=0.46, total_h=tree_h))
            walls_xml.append(_build_pine_tree_visual_xml(t_tag, float(wx), tree_y, base_r=0.46, total_h=tree_h))

    decor_lamps_xml = ""

    lx, ly, lz = LANDING_PAD_POS
    tree_mesh_assets.append(_build_pine_tree_mesh_assets_xml("xmas_grand", base_r=0.74, total_h=3.20))
    grand_xmas_tree_xml = _build_pine_tree_visual_xml("xmas_grand", lx + 1.38, ly, base_r=0.74, total_h=3.20)

    return f"""<mujoco model="MAYDAY-PFN Winter Forest & Streetlamp Trail">
  <compiler autolimits="true" assetdir="{assets_dir}"/>
  <option timestep="{timestep:.5f}" density="1.225" viscosity="1.8e-5" integrator="implicitfast"/>

  <visual>
    <global offwidth="1920" offheight="1080" azimuth="145" elevation="-18" fovy="44"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight diffuse="0.28 0.34 0.44" ambient="0.20 0.25 0.34" specular="0.22 0.26 0.34"/>
    <rgba haze="0.09 0.15 0.25 1.0"/>
    <map fogstart="5.5" fogend="24.0" znear="0.05" zfar="50.0"/>
  </visual>

  <asset>
    <texture name="x2_tex" type="2d" file="X2_lowpoly_texture_SpinningProps_1024.png"/>
    <mesh name="X2_lowpoly" file="X2_lowpoly.obj" scale="0.01 0.01 0.01"/>
    {"\n    ".join(tree_mesh_assets)}

    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="0.10 0.18 0.32" rgb2="0.03 0.06 0.13" width="512" height="3072"/>
    <texture name="snow_tex" type="2d" builtin="flat"
             rgb1="0.20 0.28 0.39" rgb2="0.18 0.25 0.36" width="256" height="256"/>

    <material name="snow_floor" texture="snow_tex" reflectance="0.12" specular="0.35" shininess="0.45"/>
    <material name="snow_ground_bank" rgba="0.26 0.35 0.48 1.0" specular="0.30" shininess="0.35"/>
    <material name="fresh_snow" rgba="0.86 0.92 0.99 1.0" specular="0.45" shininess="0.55"/>
    <material name="pine_bark" rgba="0.28 0.17 0.10 1.0" specular="0.12" shininess="0.15"/>
    <material name="pine_needle_dark" rgba="0.06 0.26 0.15 1.0" specular="0.18" shininess="0.25"/>
    <material name="pine_needle_mid" rgba="0.08 0.32 0.18 1.0" specular="0.20" shininess="0.28"/>
    <material name="wrought_iron" rgba="0.11 0.13 0.17 1.0" specular="0.55" shininess="0.65"/>
    <material name="lantern_amber" rgba="1.00 0.80 0.36 0.96" emission="0.88" specular="0.85"/>
    <material name="gold_pad" rgba="1.00 0.78 0.15 0.95" emission="0.48" specular="0.8"/>
    <material name="orb_red" rgba="0.96 0.16 0.22 1.0" emission="0.65" specular="0.9"/>
    <material name="orb_cyan" rgba="0.15 0.92 1.00 1.0" emission="0.65" specular="0.9"/>
    {"".join(materials_xml)}
  </asset>

  <worldbody>
    <!-- Moonlight & fill lights across the winter pine woods -->
    <light name="moon_key" pos="6 -5 10" dir="-0.2 0.45 -0.85" diffuse="0.58 0.68 0.86" specular="0.35 0.42 0.55" directional="true" castshadow="true"/>
    <light name="forest_fill" pos="7 4 6" dir="0 -0.5 -0.8" diffuse="0.24 0.34 0.50" directional="false" castshadow="false"/>
    <light name="pad_beacon_light" pos="{lx:.2f} {ly:.2f} 2.6" dir="0 0 -1" diffuse="0.95 0.76 0.32" attenuation="1.0 0.10 0.02" castshadow="false"/>
    <light name="xmas_tree_glow" pos="{lx + 1.10:.2f} {ly:.2f} 2.9" dir="-0.3 0 -1" diffuse="0.95 0.82 0.42" attenuation="0.8 0.07 0.015" castshadow="false"/>

    <!-- Twilight snow-packed forest trail floor -->
    <geom name="canyon_floor" type="plane" size="25 12 0.05" material="snow_floor"
          contype="1" conaffinity="1" group="0" friction="0.10 0.005 0.001"/>

    <!-- Wooden/stone winter departure deck -->
    <geom name="launch_pad" type="cylinder" size="0.85 0.03" pos="0 0 0.03"
          rgba="0.22 0.34 0.48 0.95" contype="1" conaffinity="1" group="0"/>
    <geom name="launch_pad_rim" type="cylinder" size="0.89 0.02" pos="0 0 0.02"
          material="fresh_snow" contype="0" conaffinity="0" group="0"/>

    <!-- Elf Pine's Illuminated Delivery Pad + Grand Decorated Snow-Dusted Christmas Tree -->
    <geom name="delivery_pad_base" type="cylinder" size="1.10 0.04" pos="{lx:.2f} {ly:.2f} {lz:.2f}"
          rgba="0.18 0.24 0.32 1.0" contype="1" conaffinity="1" group="0" friction="0.85 0.02 0.01"/>
    <geom name="delivery_pad_ring" type="cylinder" size="0.88 0.045" pos="{lx:.2f} {ly:.2f} {lz:.2f}"
          material="gold_pad" contype="0" conaffinity="0" group="0"/>
    <geom name="delivery_pad_bullseye" type="cylinder" size="0.34 0.05" pos="{lx:.2f} {ly:.2f} {lz:.2f}"
          rgba="0.15 0.95 0.65 0.95" contype="0" conaffinity="0" group="0"/>

    {grand_xmas_tree_xml}
    <geom name="tree_star" type="sphere" size="0.16" pos="{lx + 1.38:.2f} {ly:.2f} 2.98"
          material="gold_pad" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb1" type="sphere" size="0.075" pos="{lx + 0.58:.2f} 0.32 0.78"
          material="orb_red" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb2" type="sphere" size="0.075" pos="{lx + 0.60:.2f} -0.34 0.74"
          material="gold_pad" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb3" type="sphere" size="0.070" pos="{lx + 0.72:.2f} 0.26 1.26"
          material="orb_cyan" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb4" type="sphere" size="0.070" pos="{lx + 0.74:.2f} -0.26 1.24"
          material="orb_red" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb5" type="sphere" size="0.068" pos="{lx + 0.88:.2f} 0.08 1.72"
          material="gold_pad" contype="0" conaffinity="0" group="0"/>
    <geom name="tree_orb6" type="sphere" size="0.062" pos="{lx + 1.04:.2f} -0.12 2.18"
          material="orb_cyan" contype="0" conaffinity="0" group="0"/>
    <geom name="under_tree_gift1" type="box" size="0.14 0.14 0.12" pos="{lx + 1.02:.2f} 0.56 0.12"
          rgba="0.88 0.14 0.20 1.0" contype="0" conaffinity="0" group="0"/>
    <geom name="under_tree_gift2" type="box" size="0.12 0.15 0.10" pos="{lx + 1.05:.2f} -0.52 0.10"
          rgba="0.16 0.55 0.92 1.0" contype="0" conaffinity="0" group="0"/>

    {decor_lamps_xml}
    {"".join(obstacles_xml)}
    {"".join(walls_xml)}
    {"".join(bodies_xml)}
  </worldbody>

  <actuator>
    {"".join(actuators_xml)}
  </actuator>

  <sensor>
    {"".join(sensors_xml)}
  </sensor>
</mujoco>
"""
