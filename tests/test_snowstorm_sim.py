"""Physics, LiDAR, NaN-blackout, and damaged-rotor controllability unit tests."""

from __future__ import annotations

import numpy as np

from mayday_pfn.env.snowstorm_sim import HOVER_THRUST_PER_ROTOR, SnowstormCanyonSim


def test_hover_and_non_colliding_ghost_drones() -> None:
    """Three drones at identical start coordinates must not collide with each other."""
    sim = SnowstormCanyonSim(
        drone_names=("tabpfn", "pid", "mlp"),
        wind_intensity=0.0,
        strike_time=None,
        nan_blackout_time=None,
    )
    states = sim.reset()
    hover_cmd = np.full(4, HOVER_THRUST_PER_ROTOR)
    for _ in range(15):
        states = sim.step({k: hover_cmd for k in ("tabpfn", "pid", "mlp")})

    # All 3 drones should hover near z=1.15 m identically without inter-drone collisions
    z_vals = [states[k].pos[2] for k in ("tabpfn", "pid", "mlp")]
    assert all(1.02 < z < 1.28 for z in z_vals), f"Unexpected hover altitudes: {z_vals}"
    assert np.allclose(states["tabpfn"].pos, states["pid"].pos, atol=1e-6)
    assert not any(states[k].crashed for k in ("tabpfn", "pid", "mlp"))


def test_damaged_rotor3_physical_recoverability() -> None:
    """Verify Rotor #3 at 42% efficiency can physically hold level hover within [0, 13] N."""
    sim = SnowstormCanyonSim(
        drone_names=("tabpfn",),
        wind_intensity=0.0,
        strike_time=0.0,  # Broken from t=0
        strike_rotor_idx=2,
        strike_efficiency=0.42,
    )
    sim.reset()
    # Compensated command: boost Rotor #3 by 1/0.42 (~9.37 N <= 13.0 N!)
    comp_cmd = np.array(
        [
            HOVER_THRUST_PER_ROTOR,
            HOVER_THRUST_PER_ROTOR,
            HOVER_THRUST_PER_ROTOR / 0.42,
            HOVER_THRUST_PER_ROTOR,
        ]
    )
    assert np.all(comp_cmd <= 13.0)
    for _ in range(25):
        states = sim.step({"tabpfn": comp_cmd})

    st = states["tabpfn"]
    assert not st.crashed
    assert abs(st.pos[2] - 1.15) < 0.12, f"Compensated drone lost altitude: z={st.pos[2]}"


def test_lidar_detects_bimodal_pillar_and_nan_blackout() -> None:
    """Central LiDAR rays looking +X from (2.0, 0.0, 1.15) must detect the bimodal pillar at x=4.5."""
    sim = SnowstormCanyonSim(
        drone_names=("tabpfn",),
        strike_time=None,
        nan_blackout_time=0.05,
    )
    states = sim.reset(start_pos_overrides={"tabpfn": (2.0, 0.0, 1.15)})
    lidar0 = states["tabpfn"].lidar_ranges
    assert not np.isnan(lidar0).any()
    # Center rays (indices 7, 8) point straight at pillar_bimodal_center (x=4.5, r=0.46 -> dist ~ 2.04 m)
    assert 1.7 < min(lidar0[7], lidar0[8]) < 2.4, f"Center rays missed bimodal pillar: {lidar0[6:10]}"

    # Step past nan_blackout_time=0.05s and verify real NaNs appear
    states2 = sim.step({"tabpfn": np.full(4, HOVER_THRUST_PER_ROTOR)})
    states2 = sim.step({"tabpfn": np.full(4, HOVER_THRUST_PER_ROTOR)})
    assert states2["tabpfn"].nan_active
    assert np.isnan(states2["tabpfn"].lidar_ranges).sum() == 3
    assert np.isnan(states2["tabpfn"].wind_sensed).sum() == 2
