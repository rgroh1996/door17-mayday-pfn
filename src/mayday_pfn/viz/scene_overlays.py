"""3D holographic & escalating blizzard overlays injected directly into MuJoCo's `mjvScene`.

Features an escalating 3D Arctic snowstorm (`storm_severity` ramping from 0.35 -> 1.00):
  - Camera-corridor high-density 3D snowflakes (`mjGEOM_SPHERE`) + wind-whipped snow streaks (`mjGEOM_CAPSULE`)
  - Long translucent 3D wind-gust ribbons showing crosswind shear between the ice pillars
  - Dynamic 4-rotor thrust plumes + Rotor #3 ice-shatter sparks & emerald self-healing boost glow
  - Clean color-coded 3D flight trails and crash markers for all 3 drones.
"""

from __future__ import annotations

import mujoco
import numpy as np

from mayday_pfn.env.snowstorm_sim import compute_wind_field

IDENTITY_MAT9 = np.eye(3, dtype=np.float64).reshape(-1)


def compute_storm_severity(t_sim: float, chapter: str = "") -> float:
    """Escalating blizzard intensity in [0.30, 1.00]: calm flurry at launch -> full whiteout gale by t=6.5s."""
    if chapter == "INTRO":
        return 0.32
    if chapter == "VICTORY":
        return 0.45  # Storm softens slightly in the warm Christmas tree clearing
    # Smooth escalation: 0.32 at t=0 -> 0.78 at t=3.5s (Rotor #3 Ice Strike) -> 1.00 at t=6.6s (Frozen NaN gale!)
    s1 = np.clip(t_sim / 3.5, 0.0, 1.0)
    s2 = np.clip((t_sim - 3.5) / 3.1, 0.0, 1.0)
    sev = 0.32 + 0.44 * (s1 * s1 * (3.0 - 2.0 * s1)) + 0.24 * (s2 * s2 * (3.0 - 2.0 * s2))
    return float(np.clip(sev, 0.30, 1.0))


def _add_sphere(
    scene: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    rgba: tuple[float, float, float, float],
    emission: float = 0.65,
) -> None:
    if scene.ngeom >= scene.maxgeom - 1:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        IDENTITY_MAT9,
        np.asarray(rgba, dtype=np.float32),
    )
    g.emission = emission
    scene.ngeom += 1


def _add_capsule(
    scene: mujoco.MjvScene,
    p_from: np.ndarray,
    p_to: np.ndarray,
    width: float,
    rgba: tuple[float, float, float, float],
    emission: float = 0.55,
) -> None:
    if scene.ngeom >= scene.maxgeom - 1:
        return
    p1 = np.asarray(p_from, dtype=np.float64)
    p2 = np.asarray(p_to, dtype=np.float64)
    if float(np.linalg.norm(p2 - p1)) < 1e-4:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        IDENTITY_MAT9,
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(width), p1, p2)
    g.emission = emission
    scene.ngeom += 1


class SnowParticleField:
    """High-visibility escalating 3D blizzard system (flakes + wind streaks + gust ribbons)."""

    def __init__(self, n_particles: int = 620, seed: int = 17) -> None:
        self.n = n_particles
        rng = np.random.default_rng(seed)
        # Local box offsets around camera focus so particle density stays rich right in front of the viewer!
        self.local_offsets = np.column_stack(
            [
                rng.uniform(-3.6, 6.8, size=self.n),
                rng.uniform(-3.4, 3.4, size=self.n),
                rng.uniform(0.08, 3.6, size=self.n),
            ]
        )
        self.sizes = rng.uniform(0.008, 0.021, size=self.n)
        self.is_streak = rng.random(self.n) < 0.62

        # 28 long translucent wind-gust stream ribbons sweeping across the canyon
        self.n_ribbons = 28
        self.ribbon_Read_seeds = np.column_stack(
            [
                rng.uniform(0.5, 15.5, size=self.n_ribbons),
                rng.uniform(-2.8, 2.8, size=self.n_ribbons),
                rng.uniform(0.35, 2.7, size=self.n_ribbons),
            ]
        )

    def inject(
        self,
        scene: mujoco.MjvScene,
        t: float,
        seed_phase: float = 0.0,
        severity: float = 0.5,
        focus_x: float = 4.0,
    ) -> None:
        # Active particle count scales dramatically with storm severity: ~210 at launch -> 620 in full gale!
        active_n = int(round(self.n * (0.34 + 0.66 * severity)))
        wind_mult = 0.75 + 1.45 * severity
        box_x = 10.4
        box_y = 6.8
        box_z = 3.5

        x_min = focus_x - 3.4
        for i in range(active_n):
            off = self.local_offsets[i]
            sample_p = np.array([focus_x + off[0] * 0.5, off[1], off[2]], dtype=np.float64)
            w = compute_wind_field(sample_p, t * 0.65, intensity=wind_mult, seed_phase=seed_phase)

            px = x_min + ((off[0] + 3.6 + w[0] * t * 0.95) % box_x)
            py = -3.4 + ((off[1] + 3.4 + w[1] * t * 0.85) % box_y)
            pz = 0.08 + ((off[2] + (w[2] - (0.95 + 0.8 * severity)) * t * 0.85) % box_z)
            p_now = np.array([px, py, pz], dtype=np.float64)

            if self.is_streak[i]:
                w_now = compute_wind_field(p_now, t, intensity=wind_mult, seed_phase=seed_phase) + np.array(
                    [0.0, 0.0, -(0.9 + 0.7 * severity)]
                )
                streak_len = 0.030 + 0.058 * severity
                alpha = float(np.clip(0.38 + 0.44 * severity, 0.3, 0.88))
                width = float(self.sizes[i] * (0.55 + 0.35 * severity))
                _add_capsule(
                    scene,
                    p_now,
                    p_now + streak_len * w_now,
                    width=width,
                    rgba=(0.88, 0.95, 1.0, alpha),
                    emission=0.72,
                )
            else:
                alpha = float(np.clip(0.45 + 0.45 * severity, 0.35, 0.92))
                rad = float(self.sizes[i] * (0.85 + 0.45 * severity))
                _add_sphere(scene, p_now, radius=rad, rgba=(0.92, 0.97, 1.0, alpha), emission=0.78)

        # Inject sweeping 3D blizzard wind-gust ribbons as storm intensifies (severity > 0.48)
        if severity > 0.48:
            n_rib = int(round(self.n_ribbons * np.clip((severity - 0.40) / 0.60, 0.0, 1.0)))
            rib_alpha = float(np.clip(0.10 + 0.24 * (severity - 0.40), 0.08, 0.32))
            for r_i in range(n_rib):
                rp = self.ribbon_Read_seeds[r_i]
                rx = x_min + ((rp[0] - 2.1 * t * wind_mult) % 11.0)
                ry = -3.0 + ((rp[1] + 1.6 * np.sin(1.2 * t + r_i)) % 6.0)
                rz = rp[2]
                p0 = np.array([rx, ry, rz], dtype=np.float64)
                w_r = compute_wind_field(p0, t, intensity=wind_mult, seed_phase=seed_phase)
                p1 = p0 + 0.16 * w_r
                p2 = p1 + 0.16 * compute_wind_field(p1, t + 0.08, intensity=wind_mult, seed_phase=seed_phase)
                _add_capsule(scene, p0, p1, width=0.007, rgba=(0.72, 0.88, 1.0, rib_alpha), emission=0.65)
                _add_capsule(scene, p1, p2, width=0.005, rgba=(0.72, 0.88, 1.0, rib_alpha * 0.7), emission=0.65)


def inject_flight_trails(
    scene: mujoco.MjvScene,
    trails: dict[str, np.ndarray],
    crash_points: dict[str, np.ndarray | None],
) -> None:
    """Draw sleek 3D flight path ribbons behind each drone and impact markers on baseline crashes."""
    styles = {
        "tabpfn": ((0.06, 0.92, 1.00), 0.011),
        "pid": ((1.00, 0.62, 0.10), 0.008),
        "mlp": ((1.00, 0.20, 0.34), 0.008),
    }
    for name, pts in trails.items():
        if len(pts) < 2:
            continue
        rgb, width = styles[name]
        step = max(1, len(pts) // 38)
        sub = pts[::step]
        if not np.allclose(sub[-1], pts[-1]):
            sub = np.vstack([sub, pts[-1]])
        n_seg = len(sub) - 1
        for i in range(n_seg):
            alpha = 0.16 + 0.68 * ((i + 1) / n_seg)
            _add_capsule(
                scene,
                sub[i],
                sub[i + 1],
                width=width,
                rgba=(rgb[0], rgb[1], rgb[2], alpha),
                emission=0.65,
            )

    for name in ("mlp", "pid"):
        cp = crash_points.get(name)
        if cp is not None:
            rgb = styles[name][0]
            _add_sphere(scene, cp, radius=0.085, rgba=(rgb[0], rgb[1], rgb[2], 0.85))
            _add_sphere(scene, cp, radius=0.145, rgba=(1.0, 0.25, 0.15, 0.30))


def inject_rotor_plumes_and_strike_fx(
    scene: mujoco.MjvScene,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    t: float,
    cmd_tabpfn: np.ndarray,
    eff_tabpfn: np.ndarray,
    strike_active: bool,
    adapted: bool,
) -> None:
    """Visualize per-rotor delivered thrust plumes, Rotor #3 strike sparks, and TabPFN-4 boost compensation."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tabpfn_x2")
    R = data.xmat[body_id].reshape(3, 3)
    down_dir = -R[:, 2]

    for m_idx in range(4):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"tabpfn_thrust{m_idx + 1}")
        s_pos = data.site_xpos[sid].copy()
        eff_f = float(eff_tabpfn[m_idx])
        cmd_f = float(cmd_tabpfn[m_idx])

        is_struck_rotor = strike_active and (m_idx == 2)
        plume_len = 0.035 + 0.030 * eff_f
        if is_struck_rotor and not adapted:
            rgba = (1.0, 0.14, 0.22, 0.92)
        elif is_struck_rotor and adapted:
            rgba = (0.15, 1.0, 0.62, 0.88)
        else:
            rgba = (0.08, 0.90, 1.0, 0.68)

        _add_capsule(scene, s_pos, s_pos + down_dir * plume_len, width=0.018, rgba=rgba, emission=0.80)

        if is_struck_rotor:
            cmd_len = 0.035 + 0.030 * cmd_f
            _add_capsule(
                scene,
                s_pos,
                s_pos + down_dir * cmd_len,
                width=0.030,
                rgba=(0.15, 0.95, 1.0, 0.25) if adapted else (1.0, 0.35, 0.15, 0.34),
                emission=0.70,
            )
            dt_strike = t - 3.50
            if 0.0 <= dt_strike <= 0.52:
                n_sparks = 16
                for sp in range(n_sparks):
                    ang = 2.0 * np.pi * sp / n_sparks + 3.5 * dt_strike
                    elev = 0.45 * np.sin(sp * 2.1)
                    d_vec = np.array([np.cos(ang), np.sin(ang), elev], dtype=np.float64)
                    r_in = 0.05 + 0.65 * dt_strike
                    r_out = r_in + 0.10
                    fade = float(np.clip(1.0 - dt_strike / 0.52, 0.15, 1.0))
                    _add_capsule(
                        scene,
                        s_pos + d_vec * r_in,
                        s_pos + d_vec * r_out,
                        width=0.008,
                        rgba=(1.0, 0.52, 0.12, fade),
                        emission=0.95,
                    )


def inject_bimodal_ribbons(*args, **kwargs) -> None:
    """Kept as no-op for clean backward API compatibility."""
    return None
