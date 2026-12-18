"""Execute the 3-Drone Snowstorm Canyon Gauntlet with live TabPFN-4 in the control loop.

Simulates 3 non-colliding Skydio X2 quadrotors simultaneously in the same Arctic canyon:
  1. `tabpfn`: MAYDAY-PFN powered by TabPFN-4 (`v4_default`, `fit_with_cache`, `sample_weight`,
               `label_reliability`, `output_type="full"` bimodal mode + q85 quantile, NaN immunity).
  2. `pid`:    Classical geometric SE(3) + PID controller (fixed healthy actuator allocation).
  3. `mlp`:    3-layer PyTorch Mean-BC MLP trained on the same workshop flight logs.

Records full 200 Hz MuJoCo generalized coordinates (`qpos`), rotor commands, effective thrusts,
and TabPFN-4 `BarDistribution` density snapshots to `outputs/mission_rollout.npz` for deterministic
1080p / 60 FPS multi-camera bullet-time rendering.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from mayday_pfn.controllers.baselines import ClassicalSE3PIDBaseline, MeanBCMLPBaseline
from mayday_pfn.controllers.mayday_controller import MaydayTabPFN4Controller
from mayday_pfn.data.generate_logs import save_or_load_workshop_logs
from mayday_pfn.diagnostics.thinking_audit import run_thinking_fleet_audit
from mayday_pfn.env.snowstorm_sim import SnowstormCanyonSim


def run_gauntlet_mission(
    backend: str = "tabpfn4",
    output_dir: Path = Path("outputs"),
    max_steps: int = 245,
    seed: int = 7,
    run_audit: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Preparing Elf Pine's noisy workshop logs (cache: {output_dir / 'cache'})...")
    logs = save_or_load_workshop_logs(output_dir / "cache", force_regen=True)
    print(f"      nav_df={logs.nav_df.shape}, alloc_df={logs.alloc_df.shape}, fleet_audit_df={logs.fleet_audit_df.shape}")

    print(f"[2/4] Fitting controllers (TabPFN backend='{backend}' + Mean-BC MLP + Classical SE3/PID)...")
    t_fit0 = time.perf_counter()
    tabpfn_ctrl = MaydayTabPFN4Controller(backend=backend, use_sample_weights=True)
    tabpfn_ctrl.fit_from_logs(logs)
    print(f"      TabPFN-4 KV-cached Navigator & InverseAllocator fitted in {time.perf_counter() - t_fit0:.1f}s")

    mlp_ctrl = MeanBCMLPBaseline(impute_nans_at_test=False, seed=0)
    mlp_ctrl.fit_from_logs(logs, epochs=220)

    pid_ctrl = ClassicalSE3PIDBaseline(branch=1)

    sim = SnowstormCanyonSim(
        drone_names=("tabpfn", "pid", "mlp"),
        physics_dt=0.005,
        control_substeps=8,  # 25 Hz control ticks, 200 Hz RK/implicitfast physics
        wind_intensity=1.0,
        strike_time=3.50,
        strike_rotor_idx=2,
        strike_efficiency=0.42,  # -58% thrust on Rotor #3!
        nan_blackout_time=6.60,
        seed=seed,
    )
    states = sim.reset(
        start_pos_overrides={
            "tabpfn": (0.00, 0.00, 1.15),
            "pid": (-0.34, 0.00, 1.24),
            "mlp": (-0.18, 0.00, 1.04),
        }
    )

    # High-resolution 200 Hz physics trace buffers (for silky-smooth 0.2x bullet-time rendering!)
    phys_times: list[float] = []
    phys_qpos: list[np.ndarray] = []
    phys_ctrl_cmd: list[np.ndarray] = []      # (3, 4) commanded thrusts
    phys_eff_thrust: list[np.ndarray] = []    # (3, 4) delivered physical thrusts
    phys_crashed: list[np.ndarray] = []       # (3,) bool
    phys_delivered: list[np.ndarray] = []     # (3,) bool

    # Control-rate (25 Hz) TabPFN-4 BarDistribution & telemetry buffers
    ctrl_times: list[float] = []
    ctrl_phases: list[str] = []
    ctrl_v_cmd: list[np.ndarray] = []
    ctrl_v_mean: list[np.ndarray] = []
    ctrl_v_left: list[np.ndarray] = []
    ctrl_v_right: list[np.ndarray] = []
    ctrl_vy_grid: np.ndarray | None = None
    ctrl_vy_density: list[np.ndarray] = []
    ctrl_vy_bimodality: list[float] = []
    ctrl_vy_q10_q90: list[np.ndarray] = []
    ctrl_u0_est: list[np.ndarray] = []
    ctrl_residual: list[np.ndarray] = []
    ctrl_probe_rows: list[int] = []
    ctrl_nan_active: list[bool] = []
    ctrl_strike_active: list[bool] = []
    ctrl_lidar: list[np.ndarray] = []
    ctrl_wind: list[np.ndarray] = []

    print(f"[3/4] Flying 3-Drone Snowstorm Canyon Gauntlet ({max_steps} control steps = {max_steps * sim.control_dt:.1f}s sim time)...")
    t_loop0 = time.perf_counter()

    for step_idx in range(max_steps):
        st_tab = states["tabpfn"]
        st_pid = states["pid"]
        st_mlp = states["mlp"]

        last_info = info if step_idx > 0 else None
        if not st_tab.crashed:
            info = tabpfn_ctrl.step(st_tab, sim.control_dt)
        elif last_info is None:
            info = tabpfn_ctrl.step(st_tab, sim.control_dt)
        cmd_tab = np.zeros(4) if st_tab.crashed else info.u_cmd
        cmd_pid = pid_ctrl.step(st_pid, sim.control_dt)
        cmd_mlp = np.zeros(4) if st_mlp.crashed else mlp_ctrl.step(st_mlp)

        # Synchronize PID branch to whichever branch TabPFN-4 committed to at Gate 1 for dramatic neck-and-neck race!
        if tabpfn_ctrl.committed_branch is not None:
            pid_ctrl.branch = tabpfn_ctrl.committed_branch

        # Record 25 Hz TabPFN-4 distributional HUD telemetry
        ctrl_times.append(float(sim.data.time))
        ctrl_phases.append(info.phase)
        ctrl_v_cmd.append(info.v_cmd)
        ctrl_v_mean.append(info.v_mean)
        ctrl_v_left.append(info.v_left_mode)
        ctrl_v_right.append(info.v_right_mode)
        if info.vy_dist is not None:
            ctrl_vy_grid = info.vy_dist.grid
            ctrl_vy_density.append(info.vy_dist.density)
            ctrl_vy_bimodality.append(info.vy_dist.bimodality_score)
            ctrl_vy_q10_q90.append(np.array([info.vy_dist.q10, info.vy_dist.q50, info.vy_dist.q85, info.vy_dist.q90]))
        else:
            ctrl_vy_density.append(np.zeros(160))
            ctrl_vy_bimodality.append(0.0)
            ctrl_vy_q10_q90.append(np.zeros(4))
        ctrl_u0_est.append(info.u0_hover_est)
        ctrl_residual.append(info.innovation_residual)
        ctrl_probe_rows.append(info.probe_rows_collected)
        ctrl_nan_active.append(st_tab.nan_active)
        ctrl_strike_active.append(st_tab.strike_active)
        ctrl_lidar.append(st_tab.lidar_ranges.copy())
        ctrl_wind.append(st_tab.wind_sensed.copy())

        # Step physics 1 substep at a time (200 Hz) so we capture every 5ms qpos frame!
        cmds = {"tabpfn": cmd_tab, "pid": cmd_pid, "mlp": cmd_mlp}
        for _ in range(sim.control_substeps):
            sim._apply_aerodynamics()
            cmd_mat = np.zeros((3, 4), dtype=np.float64)
            eff_mat = np.zeros((3, 4), dtype=np.float64)
            for d_i, name in enumerate(("tabpfn", "pid", "mlp")):
                eff = sim.get_rotor_efficiency(name)
                c = np.zeros(4) if sim.crashed[name] else np.clip(cmds[name], 0.0, 13.0)
                sim.last_cmd[name] = c
                e_t = eff * c
                if eff[sim.strike_rotor_idx] < 0.99 and not sim.crashed[name]:
                    e_t[sim.strike_rotor_idx] = np.clip(
                        e_t[sim.strike_rotor_idx] + 0.08 * np.sin(85.0 * sim.data.time), 0.0, 13.0
                    )
                sim.last_eff_thrust[name] = e_t
                for m_i, aid in enumerate(sim._ids[name]["act_ids"]):
                    sim.data.ctrl[aid] = e_t[m_i]
                cmd_mat[d_i] = c
                eff_mat[d_i] = e_t

            mujoco.mj_step(sim.model, sim.data)
            phys_times.append(float(sim.data.time))
            phys_qpos.append(sim.data.qpos.copy())
            phys_ctrl_cmd.append(cmd_mat)
            phys_eff_thrust.append(eff_mat)
            phys_crashed.append(np.array([sim.crashed["tabpfn"], sim.crashed["pid"], sim.crashed["mlp"]], dtype=bool))
            phys_delivered.append(
                np.array([sim.delivered["tabpfn"], sim.delivered["pid"], sim.delivered["mlp"]], dtype=bool)
            )

        states = sim.get_states()

        if step_idx % 25 == 0 or info.phase == "MAYDAY_PROBING" and info.probe_rows_collected in (1, 11):
            print(
                f"      t={sim.data.time:4.2f}s | phase={info.phase:16s} | "
                f"TabPFN pos=({states['tabpfn'].pos[0]:5.2f}, {states['tabpfn'].pos[1]:+5.2f}, {states['tabpfn'].pos[2]:4.2f}) "
                f"u0_R3={info.u0_hover_est[2]:4.2f}N | "
                f"PID crashed={states['pid'].crashed} | MLP crashed={states['mlp'].crashed}"
            )

        # Allow 1.0s settle hover over golden pad once delivered
        if states["tabpfn"].delivered and states["tabpfn"].pos[0] >= 14.25 and sim.data.time > 8.6:
            # Hold extra 20 steps for cinematic touchdown shot
            if step_idx > 225:
                break

    wall_s = time.perf_counter() - t_loop0
    print(f"      Rollout completed in {wall_s:.1f}s wall-clock.")

    audit_summary = {}
    audit_cache_file = output_dir / "thinking_fleet_audit.json"
    if run_audit and backend == "tabpfn4":
        print("[4/4] Running TabPFN-4-Thinking grouped fleet audit...")
        audit_summary = run_thinking_fleet_audit(output_dir)
        for m_name, metrics in audit_summary["models"].items():
            print(f"      {m_name:42s}: ROC-AUC={metrics['roc_auc']:.4f} | Acc={metrics['accuracy']:.4f}")
    elif audit_cache_file.exists():
        audit_summary = json.loads(audit_cache_file.read_text())

    npz_path = output_dir / "mission_rollout.npz"
    np.savez_compressed(
        npz_path,
        phys_times=np.asarray(phys_times, dtype=np.float64),
        phys_qpos=np.asarray(phys_qpos, dtype=np.float64),
        phys_ctrl_cmd=np.asarray(phys_ctrl_cmd, dtype=np.float64),
        phys_eff_thrust=np.asarray(phys_eff_thrust, dtype=np.float64),
        phys_crashed=np.asarray(phys_crashed, dtype=bool),
        phys_delivered=np.asarray(phys_delivered, dtype=bool),
        ctrl_times=np.asarray(ctrl_times, dtype=np.float64),
        ctrl_phases=np.asarray(ctrl_phases),
        ctrl_v_cmd=np.asarray(ctrl_v_cmd, dtype=np.float64),
        ctrl_v_mean=np.asarray(ctrl_v_mean, dtype=np.float64),
        ctrl_v_left=np.asarray(ctrl_v_left, dtype=np.float64),
        ctrl_v_right=np.asarray(ctrl_v_right, dtype=np.float64),
        ctrl_vy_grid=ctrl_vy_grid if ctrl_vy_grid is not None else np.linspace(-3.0, 3.0, 160),
        ctrl_vy_density=np.asarray(ctrl_vy_density, dtype=np.float64),
        ctrl_vy_bimodality=np.asarray(ctrl_vy_bimodality, dtype=np.float64),
        ctrl_vy_q10_q90=np.asarray(ctrl_vy_q10_q90, dtype=np.float64),
        ctrl_u0_est=np.asarray(ctrl_u0_est, dtype=np.float64),
        ctrl_residual=np.asarray(ctrl_residual, dtype=np.float64),
        ctrl_probe_rows=np.asarray(ctrl_probe_rows, dtype=np.int32),
        ctrl_nan_active=np.asarray(ctrl_nan_active, dtype=bool),
        ctrl_strike_active=np.asarray(ctrl_strike_active, dtype=bool),
        ctrl_lidar=np.asarray(ctrl_lidar, dtype=np.float64),
        ctrl_wind=np.asarray(ctrl_wind, dtype=np.float64),
        seed_phase=np.array([sim.seed_phase], dtype=np.float64),
    )

    summary = {
        "backend": backend,
        "sim_duration_s": float(sim.data.time),
        "wall_clock_s": float(wall_s),
        "tabpfn": {
            "crashed": bool(states["tabpfn"].crashed),
            "delivered": bool(states["tabpfn"].delivered),
            "final_pos": [float(v) for v in states["tabpfn"].pos],
            "final_parcel_pos": [float(v) for v in states["tabpfn"].parcel_pos],
            "adapted_mid_air": bool(tabpfn_ctrl.adapted),
            "post_strike_u0_hover_est": [float(v) for v in tabpfn_ctrl._u0],
            "median_nav_latency_ms": float(np.median(tabpfn_ctrl.nav_model.call_latencies_ms)),
            "median_alloc_latency_ms": float(np.median(tabpfn_ctrl.alloc_model.call_latencies_ms)),
        },
        "pid_baseline": {
            "crashed": bool(states["pid"].crashed),
            "delivered": bool(states["pid"].delivered),
            "final_pos": [float(v) for v in states["pid"].pos],
        },
        "mlp_baseline": {
            "crashed": bool(states["mlp"].crashed),
            "delivered": bool(states["mlp"].delivered),
            "final_pos": [float(v) for v in states["mlp"].pos],
        },
        "thinking_fleet_audit": audit_summary,
    }
    with open(output_dir / "mission_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== MISSION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MAYDAY-PFN 3-Drone Snowstorm Canyon Gauntlet")
    parser.add_argument("--backend", choices=["tabpfn4", "local_fast"], default="tabpfn4")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-audit", action="store_true")
    args = parser.parse_args()
    run_gauntlet_mission(
        backend=args.backend,
        output_dir=args.output_dir,
        seed=args.seed,
        run_audit=not args.no_audit,
    )
