"""Unit and live TabPFN-4 integration tests for bimodal BarDistribution and rotor recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mayday_pfn.controllers.baselines import ClassicalSE3PIDBaseline, MeanBCMLPBaseline
from mayday_pfn.data.generate_logs import NAV_FEATURE_COLS, NAV_TARGET_COLS, save_or_load_workshop_logs, state_to_nav_features
from mayday_pfn.env.snowstorm_sim import SnowstormCanyonSim
from mayday_pfn.models.tabpfn_backend import PooledTabPFNRegressor, analyze_bar_distribution


def test_bimodal_bar_distribution_decoder() -> None:
    """Synthetic two-peak logits must yield high bimodality_score and distinct Left/Right peaks."""
    borders = np.linspace(-3.0, 3.0, 401)
    centers = 0.5 * (borders[:-1] + borders[1:])
    # Symmetric bimodal density with peaks at -1.6 and +1.6
    log_p = np.log(0.5 * np.exp(-0.5 * ((centers - 1.6) / 0.25) ** 2) + 0.5 * np.exp(-0.5 * ((centers + 1.6) / 0.25) ** 2) + 1e-12)
    res = analyze_bar_distribution(
        logits_1d=log_p,
        borders_phys=borders,
        mean_val=0.0,
        median_val=0.0,
        mode_val=1.6,
        quants_1d=np.array([-1.75, 0.0, 1.65, 1.75]),
    )
    assert res.left_peak > 1.3
    assert res.right_peak < -1.3
    assert res.bimodality_score > 0.65


def test_baselines_exhibit_expected_physical_failures() -> None:
    """Verify Mean-BC MLP crashes on canyon obstacles/pillars and fixed-allocation SE3/PID fails after Rotor #3 strike."""
    logs = save_or_load_workshop_logs(Path("outputs/cache"), force_regen=False)

    mlp = MeanBCMLPBaseline(impute_nans_at_test=False, seed=0)
    mlp.fit_from_logs(logs, epochs=220)

    pid = ClassicalSE3PIDBaseline(branch=1)

    sim = SnowstormCanyonSim(
        drone_names=("mlp", "pid"),
        strike_time=3.5,
        strike_efficiency=0.42,
        nan_blackout_time=6.6,
        seed=7,
    )
    states = sim.reset()
    for _ in range(230):
        cmd_mlp = mlp.step(states["mlp"])
        cmd_pid = pid.step(states["pid"], sim.control_dt)
        states = sim.step({"mlp": cmd_mlp, "pid": cmd_pid})
        if states["mlp"].crashed and states["pid"].crashed:
            break

    assert states["mlp"].crashed and not states["mlp"].delivered
    assert states["mlp"].pos[0] < 11.0, f"Expected MLP crash before chicane, got x={states['mlp'].pos[0]:.2f}"

    assert states["pid"].pos[0] > 4.8, f"PID should clear Gate 1 before rotor strike, got x={states['pid'].pos[0]:.2f}"
    assert states["pid"].crashed and not states["pid"].delivered
