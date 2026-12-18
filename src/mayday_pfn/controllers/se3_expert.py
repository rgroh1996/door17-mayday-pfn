"""Privileged SE(3) geometric quadrotor + cable-swing-damping expert controller.

Used for:
  1. Generating Elf Pine's multi-branch historical workshop flight logs (both Left and Right
     symmetric passages around the bimodal central ice pillar at x=4.5 m).
  2. Providing the unadapted 'Classical SE(3) PID' baseline (which flies cleanly while healthy,
     but fails when Rotor #3 loses 58% thrust efficiency because its fixed allocation matrix B^-1
     saturates/misallocates pitch, roll, and yaw).
"""

from __future__ import annotations

import numpy as np

from mayday_pfn.env.canyon_xml import LANDING_PAD_POS
from mayday_pfn.env.snowstorm_sim import GRAVITY, TOTAL_MASS_KG, DroneState

# Approximate rotational inertias of Skydio X2 airframe [kg * m^2]
INERTIA_DIAG = np.array([0.036, 0.026, 0.056], dtype=np.float64)


def wrench_to_rotor_commands(
    fz_body: float,
    tau_x: float,
    tau_y: float,
    tau_z: float,
) -> np.ndarray:
    """Nominal healthy Skydio X2 inverse allocation B^-1 mapping [Fz, tx, ty, tz] -> u[0..3]."""
    s_f = fz_body
    s_x = tau_x / 0.18
    s_y = tau_y / 0.14
    s_z = tau_z / 0.0201
    u = 0.25 * np.array(
        [
            s_f - s_x + s_y - s_z,
            s_f + s_x + s_y + s_z,
            s_f + s_x - s_y - s_z,
            s_f - s_x - s_y + s_z,
        ],
        dtype=np.float64,
    )
    return np.clip(u, 0.0, 13.0)


def canyon_reference_waypoint(pos: np.ndarray, branch: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth target position and feedforward velocity along Left (+1) or Right (-1) canyon lane.

    Obstacle layout recap:
      - x=4.5, y=0.0 (r=0.46): Bimodal central ice pillar -> pass at y = branch * 1.32 m
      - x=8.8, y=±1.48 (r=0.42): Narrow central strike funnel -> pass near y = branch * 0.18 m
      - x=11.5, y=+0.85 & -1.75: Blackout chicane -> pass cleanly through gap at y = -0.42 m
      - x=14.5, y=0.0: Elf Pine's golden delivery pad -> descend smoothly to z = 0.62 m
    """
    x = float(pos[0])
    b = 1.0 if branch >= 0 else -1.0

    # Smooth Gaussian lateral reference y_ref(x) — proven collision-free clearance through all canyon gates
    gate1_bump = b * 1.35 * np.exp(-0.5 * ((x - 4.45) / 1.45) ** 2)
    funnel_guide = b * 0.16 * np.exp(-0.5 * ((x - 8.2) / 1.3) ** 2)
    chicane_bump = -0.46 * np.exp(-0.5 * ((x - 11.45) / 1.25) ** 2)
    y_ref = gate1_bump + funnel_guide + chicane_bump

    # Lookahead x target
    dist_to_pad = float(LANDING_PAD_POS[0]) - x
    if dist_to_pad > 1.6:
        vx_ff = 1.85
        x_look = min(x + 1.10, float(LANDING_PAD_POS[0]))
        z_ref = 1.32
    else:
        # Smooth approach & soft hover/delivery over golden pad
        alpha = np.clip(dist_to_pad / 1.6, 0.0, 1.0)
        vx_ff = 1.55 * alpha
        x_look = float(LANDING_PAD_POS[0])
        z_ref = 0.62 + 0.70 * alpha

    dx = 0.05
    xh = x + dx
    y_next = (
        b * 1.35 * np.exp(-0.5 * ((xh - 4.45) / 1.45) ** 2)
        + b * 0.16 * np.exp(-0.5 * ((xh - 8.2) / 1.3) ** 2)
        - 0.46 * np.exp(-0.5 * ((xh - 11.45) / 1.25) ** 2)
    )
    vy_ff = ((y_next - y_ref) / dx) * max(vx_ff, 0.4)

    pos_ref = np.array([x_look, y_ref, z_ref], dtype=np.float64)
    vel_ff = np.array([vx_ff, vy_ff, 0.0], dtype=np.float64)
    return pos_ref, vel_ff


def compute_desired_velocity(state: DroneState, branch: int = 1) -> np.ndarray:
    """Outer-loop guidance law mapping DroneState -> desired 3D velocity with cable-swing damping."""
    pos_ref, vel_ff = canyon_reference_waypoint(state.pos, branch=branch)
    pos_err = pos_ref - state.pos

    v_des = np.array(
        [
            vel_ff[0] + 0.85 * np.clip(pos_err[0], -1.2, 1.5),
            vel_ff[1] + 2.35 * pos_err[1],
            2.60 * pos_err[2],
        ],
        dtype=np.float64,
    )

    # Active pendulum parcel-swing damping: move drone slightly over the swinging parcel velocity
    v_des[0] += 0.32 * state.cable_vel[0] + 0.45 * state.cable_offset[0]
    v_des[1] += 0.32 * state.cable_vel[1] + 0.45 * state.cable_offset[1]

    v_des[0] = np.clip(v_des[0], -0.8, 2.35)
    v_des[1] = np.clip(v_des[1], -2.6, 2.6)
    v_des[2] = np.clip(v_des[2], -1.5, 1.8)
    return v_des


def velocity_to_desired_body_kinematics(
    state: DroneState,
    v_des: np.ndarray,
    yaw_des: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Geometric SE(3) attitude & rate tracker mapping desired world velocity -> (acc_body_z_des, alpha_body_des).

    Returns the exact target quantities used by TabPFN4InverseAllocator:
      - acc_body_z_des: desired specific thrust along body +Z [m/s^2]
      - alpha_body_des: desired body angular acceleration (alpha_x, alpha_y, alpha_z) [rad/s^2]
    """
    vel_err = v_des - state.vel
    a_world_des = np.array(
        [
            2.9 * vel_err[0] - 0.18 * state.cable_vel[0],
            3.1 * vel_err[1] - 0.18 * state.cable_vel[1],
            3.6 * vel_err[2] + GRAVITY,
        ],
        dtype=np.float64,
    )
    # Clamp lateral tilt to ~33 deg max bank so quadrotor remains agile and stable
    a_world_des[0] = np.clip(a_world_des[0], -5.8, 5.8)
    a_world_des[1] = np.clip(a_world_des[1], -5.8, 5.8)
    a_world_des[2] = np.clip(a_world_des[2], 3.5, 17.5)

    R = state.rot_mat
    b3_des = a_world_des / np.linalg.norm(a_world_des)
    c1_des = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0], dtype=np.float64)
    b2_raw = np.cross(b3_des, c1_des)
    b2_norm = np.linalg.norm(b2_raw)
    b2_des = b2_raw / b2_norm if b2_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    b1_des = np.cross(b2_des, b3_des)
    R_des = np.column_stack([b1_des, b2_des, b3_des])

    # SO(3) attitude error vector e_R = 0.5 * vee(R_des^T R - R^T R_des)
    skew_err = 0.5 * (R_des.T @ R - R.T @ R_des)
    e_R = np.array([skew_err[2, 1], skew_err[0, 2], skew_err[1, 0]], dtype=np.float64)

    kp_att = np.array([115.0, 125.0, 38.0], dtype=np.float64)
    kd_att = np.array([19.5, 20.5, 9.5], dtype=np.float64)
    alpha_body_des = -kp_att * e_R - kd_att * state.omega_body
    alpha_body_des = np.clip(alpha_body_des, -75.0, 75.0)

    acc_body_z_des = float(np.dot(a_world_des, R[:, 2]))
    acc_body_z_des = float(np.clip(acc_body_z_des, 3.0, 18.5))
    return acc_body_z_des, alpha_body_des


class SE3ExpertController:
    """Full nominal SE(3) controller (privileged branch choice + nominal healthy B^-1 allocation)."""

    def __init__(self, branch: int = 1) -> None:
        self.branch = branch

    def act(self, state: DroneState) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Return (rotor_cmd[4], v_des[3], acc_body_z_des, alpha_body_des[3])."""
        v_des = compute_desired_velocity(state, branch=self.branch)
        acc_z_des, alpha_des = velocity_to_desired_body_kinematics(state, v_des, yaw_des=0.0)
        fz = TOTAL_MASS_KG * acc_z_des
        tau = INERTIA_DIAG * alpha_des
        cmd = wrench_to_rotor_commands(fz, float(tau[0]), float(tau[1]), float(tau[2]))
        return cmd, v_des, acc_z_des, alpha_des
