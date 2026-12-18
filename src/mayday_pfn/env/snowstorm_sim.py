"""High-frequency MuJoCo simulation wrapper for MAYDAY-PFN.

Handles:
  - Multi-drone independent physics & actuator efficiency degradation (Rotor #3 ice strike)
  - Spatially correlated 3D turbulent snowstorm wind gusts & aerodynamic drag wrenches
  - 16-ray virtual forward LiDAR via mujoco.mj_multiRay (world-only geomgroup)
  - Freezing sensor NaN blackouts
  - Crash & parcel-delivery scoring
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from mayday_pfn.env.canyon_xml import CANYON_PILLARS, LANDING_PAD_POS, START_POS, build_canyon_xml

DRONE_MASS_KG = 1.325
PARCEL_TOTAL_MASS_KG = 0.280
TOTAL_MASS_KG = DRONE_MASS_KG + PARCEL_TOTAL_MASS_KG
GRAVITY = 9.81
HOVER_THRUST_PER_ROTOR = (TOTAL_MASS_KG * GRAVITY) / 4.0  # ~3.936 N


@dataclass
class DroneState:
    """Complete physical & sensed state for a single drone at simulation time t."""

    t: float
    pos: np.ndarray            # (3,) world IMU position [m]
    vel: np.ndarray            # (3,) world IMU linear velocity [m/s]
    quat: np.ndarray           # (4,) [w, x, y, z] body-to-world quaternion
    rot_mat: np.ndarray        # (3, 3) body-to-world rotation matrix
    omega_body: np.ndarray     # (3,) body angular velocity [rad/s]
    acc_body: np.ndarray       # (3,) accelerometer proper acceleration [m/s^2]
    parcel_pos: np.ndarray     # (3,) world parcel position [m]
    parcel_vel: np.ndarray     # (3,) world parcel linear velocity [m/s]
    cable_offset: np.ndarray   # (2,) horizontal (dx, dy) parcel offset from drone [m]
    cable_vel: np.ndarray      # (2,) horizontal (dvx, dvy) relative parcel velocity [m/s]
    lidar_ranges: np.ndarray   # (16,) forward LiDAR ranges [m] (may contain np.nan!)
    wind_sensed: np.ndarray    # (3,) pitot/anemometer wind estimate [m/s] (may contain np.nan!)
    nan_active: bool           # True when freezing sensor blackout is active
    strike_active: bool        # True after Rotor #3 ice strike has occurred (for logging/HUD only)
    crashed: bool
    delivered: bool


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_wind_field(pos: np.ndarray, t: float, intensity: float = 1.0, seed_phase: float = 0.0) -> np.ndarray:
    """Deterministic 3D turbulent Arctic canyon wind field w(p, t) in [m/s].

    Combines steady headwind, canyon crosswind shear zones, and travelling vortex gusts.
    Used both for physical aerodynamic drag and 3D snow-particle advection in the renderer.
    """
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    # Headwind along -X plus turbulent surge
    wx = -1.35 + 0.65 * np.sin(0.55 * x - 1.9 * t + seed_phase)
    # Crosswind shear along Y: strongest in the open strike basin (x ~ 6..10) & blackout chicane (x ~ 11..13)
    basin_env = np.exp(-0.5 * ((x - 7.8) / 2.2) ** 2)
    chicane_env = np.exp(-0.5 * ((x - 11.6) / 1.6) ** 2)
    wy = (
        1.85 * basin_env * np.cos(1.4 * t + 0.4 * x + seed_phase)
        - 1.65 * chicane_env * np.sin(1.8 * t - 0.5 * y + seed_phase)
        + 0.45 * np.sin(2.7 * t + 0.9 * z + seed_phase)
    )
    # Vertical downdraft / updraft eddies near pillars
    wz = -0.35 * basin_env + 0.42 * np.sin(0.8 * x + 2.3 * t + seed_phase) * np.clip(z / 1.5, 0.2, 1.2)
    return intensity * np.array([wx, wy, wz], dtype=np.float64)


class SnowstormCanyonSim:
    """Multi-drone MuJoCo snowstorm canyon simulation with scheduled physical catastrophes."""

    LIDAR_NUM_RAYS = 16
    LIDAR_MAX_RANGE = 7.0

    def __init__(
        self,
        drone_names: Sequence[str] = ("tabpfn",),
        physics_dt: float = 0.005,
        control_substeps: int = 8,
        wind_intensity: float = 1.0,
        strike_time: float | None = 3.5,
        strike_rotor_idx: int = 2,  # Rotor #3 (0-indexed: 2, front-left)
        strike_efficiency: float = 0.42,  # -58% thrust!
        nan_blackout_time: float | None = 6.6,
        seed: int = 0,
    ) -> None:
        self.drone_names = tuple(drone_names)
        self.physics_dt = physics_dt
        self.control_substeps = control_substeps
        self.control_dt = physics_dt * control_substeps
        self.wind_intensity = wind_intensity
        self.strike_time = strike_time
        self.strike_rotor_idx = strike_rotor_idx
        self.strike_efficiency = strike_efficiency
        self.nan_blackout_time = nan_blackout_time
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.seed_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))

        xml = build_canyon_xml(self.drone_names, timestep=physics_dt)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # Precompute MuJoCo IDs per drone for fast inner-loop lookup
        self._ids: dict[str, dict] = {}
        for name in self.drone_names:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_x2")
            parcel_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_parcel")
            lidar_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_lidar_origin")
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_root")
            act_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_thrust{i}")
                for i in range(1, 5)
            ]
            sensor_slices = {}
            for s_key in ("gyro", "acc", "quat", "pos", "vel", "parcel_pos", "parcel_vel"):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"{name}_{s_key}")
                adr = int(self.model.sensor_adr[sid])
                dim = int(self.model.sensor_dim[sid])
                sensor_slices[s_key] = slice(adr, adr + dim)

            self._ids[name] = {
                "body_id": body_id,
                "parcel_body_id": parcel_body_id,
                "lidar_site_id": lidar_site_id,
                "qpos_adr": int(self.model.jnt_qposadr[jnt_id]),
                "qvel_adr": int(self.model.jnt_dofadr[jnt_id]),
                "act_ids": act_ids,
                "sensors": sensor_slices,
            }

        # Precompute 16-ray LiDAR directions in drone body frame (-72 deg to +72 deg fan)
        angles = np.linspace(-np.deg2rad(72.0), np.deg2rad(72.0), self.LIDAR_NUM_RAYS)
        elev = np.where(np.arange(self.LIDAR_NUM_RAYS) % 2 == 0, 0.0, -np.deg2rad(4.0))
        self._lidar_dirs_body = np.stack(
            [np.cos(elev) * np.cos(angles), np.cos(elev) * np.sin(angles), np.sin(elev)],
            axis=1,
        ).astype(np.float64)
        self._world_geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

        self.crashed: dict[str, bool] = {n: False for n in self.drone_names}
        self.delivered: dict[str, bool] = {n: False for n in self.drone_names}
        self.last_cmd: dict[str, np.ndarray] = {
            n: np.full(4, HOVER_THRUST_PER_ROTOR, dtype=np.float64) for n in self.drone_names
        }
        self.last_eff_thrust: dict[str, np.ndarray] = {
            n: np.full(4, HOVER_THRUST_PER_ROTOR, dtype=np.float64) for n in self.drone_names
        }
        self.reset(seed=seed)

    def reset(
        self,
        seed: int | None = None,
        start_pos_overrides: dict[str, tuple[float, float, float]] | None = None,
    ) -> dict[str, DroneState]:
        """Reset simulation to initial hover state."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
            self.seed_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))

        mujoco.mj_resetData(self.model, self.data)
        for name in self.drone_names:
            qadr = self._ids[name]["qpos_adr"]
            sp = START_POS if (start_pos_overrides is None or name not in start_pos_overrides) else start_pos_overrides[name]
            self.data.qpos[qadr : qadr + 3] = sp
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            for aid in self._ids[name]["act_ids"]:
                self.data.ctrl[aid] = HOVER_THRUST_PER_ROTOR
            self.crashed[name] = False
            self.delivered[name] = False
            self.last_cmd[name] = np.full(4, HOVER_THRUST_PER_ROTOR, dtype=np.float64)
            self.last_eff_thrust[name] = np.full(4, HOVER_THRUST_PER_ROTOR, dtype=np.float64)

        mujoco.mj_forward(self.model, self.data)
        return self.get_states()

    def get_rotor_efficiency(self, name: str) -> np.ndarray:
        """True physical rotor thrust multipliers (HIDDEN from controllers!)."""
        eff = np.ones(4, dtype=np.float64)
        if self.strike_time is not None and self.data.time >= self.strike_time:
            eff[self.strike_rotor_idx] = self.strike_efficiency
        return eff

    def _cast_lidar(self, name: str, rot_mat: np.ndarray) -> np.ndarray:
        """Cast 16 virtual rangefinder rays against group-0 canyon obstacles."""
        site_id = self._ids[name]["lidar_site_id"]
        pnt = self.data.site_xpos[site_id].copy()
        dirs_world = (rot_mat @ self._lidar_dirs_body.T).T.copy()
        dirs_flat = dirs_world.reshape(-1)
        geomid = np.full(self.LIDAR_NUM_RAYS, -1, dtype=np.int32)
        dist = np.full(self.LIDAR_NUM_RAYS, -1.0, dtype=np.float64)

        mujoco.mj_multiRay(
            self.model,
            self.data,
            pnt,
            dirs_flat,
            self._world_geomgroup,
            1,
            -1,
            geomid,
            dist,
            None,
            self.LIDAR_NUM_RAYS,
            self.LIDAR_MAX_RANGE,
        )
        ranges = np.where((dist >= 0.0) & (dist <= self.LIDAR_MAX_RANGE), dist, self.LIDAR_MAX_RANGE)
        return ranges.astype(np.float64)

    def _apply_aerodynamics(self) -> None:
        """Apply 3D turbulent snowstorm wind drag forces to drone bodies and slung parcels."""
        self.data.xfrc_applied[:] = 0.0
        t = float(self.data.time)
        for name in self.drone_names:
            if self.crashed[name]:
                continue
            info = self._ids[name]
            sens = info["sensors"]
            pos = self.data.sensordata[sens["pos"]]
            vel = self.data.sensordata[sens["vel"]]
            p_pos = self.data.sensordata[sens["parcel_pos"]]
            p_vel = self.data.sensordata[sens["parcel_vel"]]

            wind_drone = compute_wind_field(pos, t, self.wind_intensity, self.seed_phase)
            wind_parcel = compute_wind_field(p_pos, t, self.wind_intensity, self.seed_phase)

            rel_drone = wind_drone - vel
            rel_parcel = wind_parcel - p_vel

            # Quadratic + linear bluff-body drag on airframe and hanging gift box
            f_drone = 0.24 * rel_drone + 0.055 * np.linalg.norm(rel_drone) * rel_drone
            f_parcel = 0.14 * rel_parcel + 0.045 * np.linalg.norm(rel_parcel) * rel_parcel

            self.data.xfrc_applied[info["body_id"], :3] = f_drone
            self.data.xfrc_applied[info["parcel_body_id"], :3] = f_parcel

    def _check_status(self, name: str, pos: np.ndarray, parcel_pos: np.ndarray, rot_mat: np.ndarray) -> None:
        """Update crash and parcel-delivery status flags."""
        if self.crashed[name]:
            return

        pad_xy = np.array(LANDING_PAD_POS[:2], dtype=np.float64)
        dist_to_pad = float(np.linalg.norm(pos[:2] - pad_xy))

        # Check pillar collision (horizontal distance to any ice pillar cylinder while below pillar top)
        for _, px, py, radius, hhalf in CANYON_PILLARS:
            if pos[2] < (2.0 * hhalf + 0.15):
                d_drone = np.hypot(pos[0] - px, pos[1] - py)
                d_parcel = np.hypot(parcel_pos[0] - px, parcel_pos[1] - py)
                if d_drone < (radius + 0.17) or d_parcel < (radius + 0.055):
                    self.crashed[name] = True
                    return

        # Check side wall impact
        if abs(pos[1]) > 2.62:
            self.crashed[name] = True
            return

        # Check upside-down flip or ground crash away from delivery pad
        up_z = float(rot_mat[2, 2])
        if up_z < -0.15:
            self.crashed[name] = True
            return
        if dist_to_pad > 1.05 and pos[2] < 0.24:
            self.crashed[name] = True
            return

        # Check successful parcel delivery at Elf Pine's golden pad
        parcel_pad_dist = float(np.linalg.norm(parcel_pos[:2] - pad_xy))
        if parcel_pad_dist < 0.78 and pos[2] < 1.35:
            self.delivered[name] = True

    def step(self, commands: dict[str, np.ndarray]) -> dict[str, DroneState]:
        """Advance physics by `control_substeps` steps under 4-rotor commands per drone."""
        for _ in range(self.control_substeps):
            self._apply_aerodynamics()
            for name in self.drone_names:
                eff = self.get_rotor_efficiency(name)
                if self.crashed[name]:
                    cmd = np.zeros(4, dtype=np.float64)
                else:
                    raw = np.asarray(commands.get(name, self.last_cmd[name]), dtype=np.float64)
                    cmd = np.clip(raw, 0.0, 13.0)
                self.last_cmd[name] = cmd
                eff_thrust = eff * cmd
                # Subtle aerodynamic flutter torque when Rotor #3 is iced/chipped
                if eff[self.strike_rotor_idx] < 0.99 and not self.crashed[name]:
                    flutter = 0.08 * np.sin(85.0 * self.data.time)
                    eff_thrust[self.strike_rotor_idx] = np.clip(eff_thrust[self.strike_rotor_idx] + flutter, 0.0, 13.0)
                self.last_eff_thrust[name] = eff_thrust
                for i, aid in enumerate(self._ids[name]["act_ids"]):
                    self.data.ctrl[aid] = eff_thrust[i]

            mujoco.mj_step(self.model, self.data)

        return self.get_states()

    def get_states(self) -> dict[str, DroneState]:
        """Extract current DroneState for every drone in the scene."""
        t = float(self.data.time)
        strike_on = self.strike_time is not None and t >= self.strike_time
        nan_on = self.nan_blackout_time is not None and t >= self.nan_blackout_time

        out: dict[str, DroneState] = {}
        for name in self.drone_names:
            sens = self._ids[name]["sensors"]
            pos = self.data.sensordata[sens["pos"]].copy()
            vel = self.data.sensordata[sens["vel"]].copy()
            quat = self.data.sensordata[sens["quat"]].copy()
            q_norm = np.linalg.norm(quat)
            if q_norm > 1e-9:
                quat = quat / q_norm
            else:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
            rot_mat = quat_to_rotmat(quat)
            omega_body = self.data.sensordata[sens["gyro"]].copy()
            acc_body = self.data.sensordata[sens["acc"]].copy()
            parcel_pos = self.data.sensordata[sens["parcel_pos"]].copy()
            parcel_vel = self.data.sensordata[sens["parcel_vel"]].copy()

            self._check_status(name, pos, parcel_pos, rot_mat)

            lidar = self._cast_lidar(name, rot_mat)
            wind = compute_wind_field(pos, t, self.wind_intensity, self.seed_phase)

            if nan_on:
                # Freezing snowstorm sensor blackout: 3 LiDAR beams + pitot Y/Z channels freeze to NaN!
                lidar = lidar.copy()
                lidar[[3, 7, 12]] = np.nan
                wind = wind.copy()
                wind[[1, 2]] = np.nan

            out[name] = DroneState(
                t=t,
                pos=pos,
                vel=vel,
                quat=quat,
                rot_mat=rot_mat,
                omega_body=omega_body,
                acc_body=acc_body,
                parcel_pos=parcel_pos,
                parcel_vel=parcel_vel,
                cable_offset=(parcel_pos[:2] - pos[:2]).copy(),
                cable_vel=(parcel_vel[:2] - vel[:2]).copy(),
                lidar_ranges=lidar,
                wind_sensed=wind,
                nan_active=nan_on,
                strike_active=strike_on,
                crashed=self.crashed[name],
                delivered=self.delivered[name],
            )
        return out
