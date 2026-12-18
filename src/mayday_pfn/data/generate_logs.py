"""Generator for Elf Pine's noisy multi-episode snowstorm flight logs.

Produces two structured pandas DataFrames tailored for TabPFN-4:
  1. `nav_df`: Multimodal canyon navigation table (symmetric Left & Right Gate-1 trajectories,
     categorical weather zones, realistic missing-sensor NaNs, plus rookie/snow-glitched logs
     annotated with `sample_weight`, `label_reliability`, and `flight_id` for `group_col`).
  2. `alloc_df`: Physical inverse-dynamics transitions mapping achieved body accelerations
     `(acc_body_z, alpha_x, alpha_y, alpha_z, state)` -> `applied_motor_cmd`, annotated with
     `sample_weight` and `label_reliability`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mayday_pfn.env.canyon_xml import LANDING_PAD_POS
from mayday_pfn.env.snowstorm_sim import DroneState, SnowstormCanyonSim

NAV_FEATURE_COLS = [
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "rot_r00",
    "rot_r10",
    "rot_r20",
    "rot_r21",
    "rot_r22",
    "cable_dx",
    "cable_dy",
    "cable_dvx",
    "cable_dvy",
    "goal_dx",
    "goal_dy",
    "wind_x",
    "wind_y",
    "wind_z",
    *[f"lidar_{i:02d}" for i in range(16)],
    "weather_zone",
]

NAV_TARGET_COLS = ["v_des_x", "v_des_y", "v_des_z"]

ALLOC_FEATURE_COLS = [
    "acc_body_z",
    "alpha_x",
    "alpha_y",
    "alpha_z",
]


def classify_weather_zone(x: float) -> str:
    """Categorical canyon zone label natively ingested by TabPFN-4."""
    if x < 2.2:
        return "launch_deck"
    if x < 6.0:
        return "bimodal_ice_gate"
    if x < 9.8:
        return "turbulent_strike_basin"
    if x < 12.8:
        return "freezing_blackout_chicane"
    return "golden_pad_approach"


def state_to_nav_features(state: DroneState) -> dict[str, float | str]:
    """Extract a single flat feature row for TabPFN4Navigator (preserving raw NaNs!)."""
    R = state.rot_mat
    row: dict[str, float | str] = {
        "pos_x": float(state.pos[0]),
        "pos_y": float(state.pos[1]),
        "pos_z": float(state.pos[2]),
        "vel_x": float(state.vel[0]),
        "vel_y": float(state.vel[1]),
        "vel_z": float(state.vel[2]),
        "rot_r00": float(R[0, 0]),
        "rot_r10": float(R[1, 0]),
        "rot_r20": float(R[2, 0]),
        "rot_r21": float(R[2, 1]),
        "rot_r22": float(R[2, 2]),
        "cable_dx": float(state.cable_offset[0]),
        "cable_dy": float(state.cable_offset[1]),
        "cable_dvx": float(state.cable_vel[0]),
        "cable_dvy": float(state.cable_vel[1]),
        "goal_dx": float(LANDING_PAD_POS[0] - state.pos[0]),
        "goal_dy": float(LANDING_PAD_POS[1] - state.pos[1]),
        "wind_x": float(state.wind_sensed[0]),
        "wind_y": float(state.wind_sensed[1]),
        "wind_z": float(state.wind_sensed[2]),
    }
    for i in range(16):
        row[f"lidar_{i:02d}"] = float(state.lidar_ranges[i])
    row["weather_zone"] = classify_weather_zone(float(state.pos[0]))
    return row


def transition_to_alloc_features(
    prev_state: DroneState,
    acc_body_z: float,
    alpha_body: np.ndarray,
) -> dict[str, float]:
    """Extract pure 4-D body wrench kinematics row for TabPFN4InverseAllocator (invariant to tilt shift)."""
    _ = prev_state
    return {
        "acc_body_z": float(acc_body_z),
        "alpha_x": float(alpha_body[0]),
        "alpha_y": float(alpha_body[1]),
        "alpha_z": float(alpha_body[2]),
    }


@dataclass
class WorkshopLogs:
    nav_df: pd.DataFrame
    alloc_df: pd.DataFrame
    fleet_audit_df: pd.DataFrame


def generate_workshop_logs(
    n_expert_episodes: int = 22,
    n_noisy_episodes: int = 10,
    seed: int = 42,
) -> WorkshopLogs:
    """Simulate Elf Pine's historical flight logbook across balanced Left/Right canyon runs."""
    from mayday_pfn.controllers.se3_expert import SE3ExpertController

    rng = np.random.default_rng(seed)
    nav_rows: list[dict] = []
    alloc_rows: list[dict] = []
    audit_rows: list[dict] = []

    total_eps = n_expert_episodes + n_noisy_episodes

    for ep in range(total_eps):
        is_expert = ep < n_expert_episodes
        # Antithetic paired twins (ep//2 shares exact wind seed & start pos across Left +1 and Right -1!)
        # so wind cannot leak branch identity -> true 50/50 Bayes-bimodal posterior on centerline y ~ 0!
        pair_id = ep // 2
        pair_rng = np.random.default_rng(seed + 1000 + pair_id * 31)
        branch = 1 if (ep % 2 == 0) else -1
        wind_scale = float(pair_rng.uniform(0.80, 1.25))
        # Wide symmetric start overlap (-0.38..+0.38m) ensures Left & Right expert demos completely overlap
        # across the centerline y in [-0.35, +0.35], making p(v_y | state) genuinely bimodal & crashing Mean-BC!
        y_jitter = float(pair_rng.uniform(-0.38, 0.38))
        z_jitter = float(pair_rng.uniform(1.08, 1.28))

        # For fleet diagnostics (TabPFN-4-Thinking), simulate partial rotor wear on some historical logs
        audit_has_fault = (not is_expert) and (ep % 3 == 0)
        ep_strike_time = 2.5 if audit_has_fault else None
        ep_strike_eff = float(rng.uniform(0.45, 0.72)) if audit_has_fault else 1.0

        sim = SnowstormCanyonSim(
            drone_names=("tabpfn",),
            physics_dt=0.005,
            control_substeps=8,  # 25 Hz logging interval (dt = 0.04s)
            wind_intensity=wind_scale,
            strike_time=ep_strike_time,
            strike_efficiency=ep_strike_eff,
            nan_blackout_time=None,
            seed=seed + pair_id * 17,
        )
        states = sim.reset(start_pos_overrides={"tabpfn": (0.0, y_jitter, z_jitter)})
        expert = SE3ExpertController(branch=branch)

        ep_survived = True
        for step_idx in range(250):  # up to 10.0s flight
            st = states["tabpfn"]
            if st.crashed:
                ep_survived = False
                break

            cmd, v_des, _, _ = expert.act(st)

            # Inject continuous 4-D orthogonal motor excitation on expert runs so inverse dynamics spans full rank
            if is_expert:
                dither = rng.normal(0.0, 0.95, size=4)
                cmd_applied = np.clip(cmd + dither, 0.0, 13.0)
            else:
                # Rookie pilot over-steering + bias toward crashing center line!
                cmd_applied = np.clip(cmd + rng.normal(0.0, 1.15, size=4), 0.0, 13.0)

            next_states = sim.step({"tabpfn": cmd_applied})
            nxt = next_states["tabpfn"]

            # Record navigation row (every 2nd step -> crisp ~2,800-row table with fast KV-cache)
            if step_idx % 2 == 0:
                feat = state_to_nav_features(st)
                # Inject realistic snow-blind NaN dropouts on 15% of training rows
                if rng.random() < 0.15:
                    for col in ("lidar_03", "lidar_07", "lidar_12", "wind_y", "wind_z"):
                        feat[col] = np.nan

                if is_expert:
                    v_label = v_des.copy()
                    sw = 5.0
                    lr = 0.98
                    grade = "expert_clean"
                else:
                    # Corrupted rookie/snowstorm log: pushes toward center pillar (y=0) & noisy vertical drift!
                    corrupt_v = np.array(
                        [
                            v_des[0] * 0.8 + float(rng.normal(0.0, 0.45)),
                            -0.5 * st.pos[1] + float(rng.normal(0.0, 0.95)),  # Pulls toward y=0 pillar!
                            v_des[2] + float(rng.normal(-0.35, 0.70)),
                        ]
                    )
                    v_label = corrupt_v
                    sw = 0.08
                    lr = 0.12
                    grade = "rookie_snow_glitch"

                feat.update(
                    {
                        "flight_id": f"flight_{ep:03d}",
                        "branch": branch,
                        "pilot_grade": grade,
                        "sample_weight": sw,
                        "label_reliability": lr,
                        "v_des_x": float(v_label[0]),
                        "v_des_y": float(v_label[1]),
                        "v_des_z": float(v_label[2]),
                    }
                )
                nav_rows.append(feat)

            # Record physical inverse-dynamics transition (only from healthy rotor physics for prior, plus glitched rows)
            if not audit_has_fault and (step_idx % 2 == 0):
                alpha_actual = (nxt.omega_body - st.omega_body) / sim.control_dt
                # Mid-interval body upward specific acceleration from onboard accelerometer
                acc_z_actual = float(nxt.acc_body[2])
                af = transition_to_alloc_features(st, acc_z_actual, alpha_actual)

                if is_expert:
                    u_target = cmd_applied.copy()
                    a_sw = 4.0
                    a_lr = 0.98
                else:
                    # Glitched actuator telemetry in messy workshop logs
                    u_target = np.clip(cmd_applied + rng.normal(0.0, 2.8, size=4), 0.0, 13.0)
                    a_sw = 0.08
                    a_lr = 0.10

                af.update(
                    {
                        "flight_id": f"flight_{ep:03d}",
                        "sample_weight": a_sw,
                        "label_reliability": a_lr,
                        "u0": float(u_target[0]),
                        "u1": float(u_target[1]),
                        "u2": float(u_target[2]),
                        "u3": float(u_target[3]),
                    }
                )
                alloc_rows.append(af)

            # Record grouped fleet telemetry window for TabPFN-4-Thinking audit
            if step_idx % 10 == 0 and step_idx >= 70:
                alpha_actual = (nxt.omega_body - st.omega_body) / sim.control_dt
                audit_rows.append(
                    {
                        "flight_id": f"flight_{ep:03d}",
                        "t": float(st.t),
                        "weather_zone": classify_weather_zone(float(st.pos[0])),
                        "acc_body_z": float(nxt.acc_body[2]),
                        "alpha_x": float(alpha_actual[0]),
                        "alpha_y": float(alpha_actual[1]),
                        "omega_roll": float(st.omega_body[0]),
                        "omega_pitch": float(st.omega_body[1]),
                        "cmd_mean": float(np.mean(cmd_applied)),
                        "cmd_r3_ratio": float(cmd_applied[2] / (np.mean(cmd_applied) + 1e-4)),
                        "cable_swing_norm": float(np.linalg.norm(st.cable_offset)),
                        "rotor_fault_active": int(audit_has_fault),
                    }
                )

            states = next_states
            if nxt.delivered and nxt.pos[0] >= 14.1:
                break

        # Tag survival outcome on audit rows for this flight_id
        for r in audit_rows:
            if r["flight_id"] == f"flight_{ep:03d}" and "flight_survived" not in r:
                r["flight_survived"] = int(ep_survived and states["tabpfn"].delivered)

    return WorkshopLogs(
        nav_df=pd.DataFrame(nav_rows),
        alloc_df=pd.DataFrame(alloc_rows),
        fleet_audit_df=pd.DataFrame(audit_rows),
    )


def save_or_load_workshop_logs(cache_dir: Path, force_regen: bool = False) -> WorkshopLogs:
    """Cache generated workshop logs to disk for deterministic reproducibility."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    nav_p = cache_dir / "pine_nav_logs.parquet"
    alloc_p = cache_dir / "pine_alloc_logs.parquet"
    audit_p = cache_dir / "pine_fleet_audit.parquet"

    if not force_regen and nav_p.exists() and alloc_p.exists() and audit_p.exists():
        return WorkshopLogs(
            nav_df=pd.read_parquet(nav_p),
            alloc_df=pd.read_parquet(alloc_p),
            fleet_audit_df=pd.read_parquet(audit_p),
        )

    logs = generate_workshop_logs()
    logs.nav_df.to_parquet(nav_p, index=False)
    logs.alloc_df.to_parquet(alloc_p, index=False)
    logs.fleet_audit_df.to_parquet(audit_p, index=False)
    return logs
