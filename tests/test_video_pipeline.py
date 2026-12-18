"""Headless 1080p offscreen MuJoCo + HUD video rendering smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mayday_pfn.env.snowstorm_sim import HOVER_THRUST_PER_ROTOR, SnowstormCanyonSim
from scripts.render_video import render_showcase_video


def test_1080p_cinema_and_hud_render_smoke(tmp_path: Path) -> None:
    """Synthesize a short 20-step rollout .npz and verify 1080p MP4 + GIF rendering."""
    sim = SnowstormCanyonSim(drone_names=("tabpfn", "pid", "mlp"), strike_time=0.1, nan_blackout_time=0.2)
    sim.reset()

    phys_times, phys_qpos, phys_cmd, phys_eff, phys_cr, phys_del = [], [], [], [], [], []
    ctrl_times, ctrl_phases = [], []

    n_ctrl = 12
    for step_i in range(n_ctrl):
        ctrl_times.append(float(sim.data.time))
        ctrl_phases.append("MAYDAY_PROBING" if step_i < 6 else "ADAPTED_RECOVERY")
        sim.step({n: np.full(4, HOVER_THRUST_PER_ROTOR) for n in ("tabpfn", "pid", "mlp")})
        phys_times.append(float(sim.data.time))
        phys_qpos.append(sim.data.qpos.copy())
        phys_cmd.append(np.full((3, 4), HOVER_THRUST_PER_ROTOR))
        phys_eff.append(np.full((3, 4), HOVER_THRUST_PER_ROTOR))
        phys_cr.append(np.array([False, step_i > 8, step_i > 4], dtype=bool))
        phys_del.append(np.array([step_i == n_ctrl - 1, False, False], dtype=bool))

    grid = np.linspace(-3.0, 3.0, 160)
    dens = 0.5 * np.exp(-0.5 * ((grid - 1.4) / 0.3) ** 2) + 0.5 * np.exp(-0.5 * ((grid + 1.4) / 0.3) ** 2)
    npz_p = tmp_path / "smoke_rollout.npz"
    np.savez_compressed(
        npz_p,
        phys_times=np.asarray(phys_times),
        phys_qpos=np.asarray(phys_qpos),
        phys_ctrl_cmd=np.asarray(phys_cmd),
        phys_eff_thrust=np.asarray(phys_eff),
        phys_crashed=np.asarray(phys_cr),
        phys_delivered=np.asarray(phys_del),
        ctrl_times=np.asarray(ctrl_times),
        ctrl_phases=np.asarray(ctrl_phases),
        ctrl_v_cmd=np.tile([1.5, 1.4, 0.1], (n_ctrl, 1)),
        ctrl_v_mean=np.tile([1.5, 0.0, 0.1], (n_ctrl, 1)),
        ctrl_v_left=np.tile([1.5, 1.4, 0.1], (n_ctrl, 1)),
        ctrl_v_right=np.tile([1.5, -1.4, 0.1], (n_ctrl, 1)),
        ctrl_vy_grid=grid,
        ctrl_vy_density=np.tile(dens, (n_ctrl, 1)),
        ctrl_vy_bimodality=np.full(n_ctrl, 0.78),
        ctrl_vy_q10_q90=np.tile([-1.6, 0.0, 1.45, 1.6], (n_ctrl, 1)),
        ctrl_u0_est=np.tile([3.9, 3.9, 9.4, 3.9], (n_ctrl, 1)),
        ctrl_residual=np.tile([0.1, 0.1, 2.3, 0.1], (n_ctrl, 1)),
        ctrl_probe_rows=np.arange(n_ctrl, dtype=np.int32),
        ctrl_nan_active=np.array([i >= 6 for i in range(n_ctrl)], dtype=bool),
        ctrl_strike_active=np.ones(n_ctrl, dtype=bool),
        ctrl_lidar=np.full((n_ctrl, 16), np.nan),
        ctrl_wind=np.full((n_ctrl, 3), np.nan),
        seed_phase=np.array([0.5]),
    )

    artifacts = render_showcase_video(rollout_path=npz_p, output_dir=tmp_path, fps=30, max_frames=18)
    assert artifacts["mp4"].exists() and artifacts["mp4"].stat().st_size > 10_000
    assert artifacts["gif"].exists() and artifacts["gif"].stat().st_size > 10_000
