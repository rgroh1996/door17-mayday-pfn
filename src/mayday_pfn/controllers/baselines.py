"""Comparison baseline controllers for the 3-Drone Snowstorm Canyon Gauntlet.

1. `MeanBCMLPBaseline`:
   3-layer PyTorch MLP trained with standard MSE behavior cloning on the raw workshop
   navigation logs (`nav_df`). Demonstrates two classic neural BC failure modes:
     - Multimodal averaging: averages symmetric Left (+y) and Right (-y) trajectories around
       Central Ice Pillar #1 -> commands `v_y ~ 0` and crashes straight into the center pillar!
     - NaN fragility: raw `np.nan` frozen sensor channels propagate `NaN` activations immediately
       unless manually imputed (and even with zero-imputation, unweighted noisy logs degrade flight).

2. `ClassicalSE3PIDBaseline`:
   Geometric SE(3) controller + integral altitude/attitude trim using the nominal healthy
   Skydio X2 allocation matrix `B^-1`. Smoothly clears Gate #1 alongside TabPFN-4, then suffers
   the exact same Rotor #3 `-58%` ice strike at `t=3.5s` — demonstrating why fixed-allocation
   PID/SE(3) control saturates and diverges under severe asymmetric actuator loss + swinging load.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from mayday_pfn.controllers.se3_expert import (
    INERTIA_DIAG,
    compute_desired_velocity,
    velocity_to_desired_body_kinematics,
    wrench_to_rotor_commands,
)
from mayday_pfn.data.generate_logs import NAV_FEATURE_COLS, NAV_TARGET_COLS, WorkshopLogs, state_to_nav_features
from mayday_pfn.env.snowstorm_sim import HOVER_THRUST_PER_ROTOR, TOTAL_MASS_KG, DroneState

WEATHER_ZONES = [
    "launch_deck",
    "bimodal_ice_gate",
    "turbulent_strike_basin",
    "freezing_blackout_chicane",
    "golden_pad_approach",
]


def _encode_nav_dataframe_numeric(df: pd.DataFrame) -> np.ndarray:
    """One-hot encode categorical weather_zone and return float32 feature matrix (preserving NaNs)."""
    num_cols = [c for c in NAV_FEATURE_COLS if c != "weather_zone"]
    X_num = df[num_cols].to_numpy(dtype=np.float32)
    zones = df["weather_zone"].astype(str).to_numpy()
    onehot = np.zeros((len(df), len(WEATHER_ZONES)), dtype=np.float32)
    for idx, z_name in enumerate(WEATHER_ZONES):
        onehot[:, idx] = (zones == z_name).astype(np.float32)
    return np.hstack([X_num, onehot])


class _PolicyMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MeanBCMLPBaseline:
    """Standard MSE Behavior Cloning PyTorch MLP trained on Elf Pine's workshop logs."""

    def __init__(self, impute_nans_at_test: bool = False, seed: int = 0) -> None:
        self.impute_nans_at_test = impute_nans_at_test
        self.seed = seed
        self.model: _PolicyMLP | None = None
        self.x_mean = np.zeros(1, dtype=np.float32)
        self.x_std = np.ones(1, dtype=np.float32)

    def fit_from_logs(self, logs: WorkshopLogs, epochs: int = 220, lr: float = 2e-3) -> None:
        torch.manual_seed(self.seed)
        X_raw = _encode_nav_dataframe_numeric(logs.nav_df[NAV_FEATURE_COLS])
        Y_raw = logs.nav_df[NAV_TARGET_COLS].to_numpy(dtype=np.float32)

        # Standard ML preprocessing during training: median/mean impute training NaNs
        col_means = np.nanmean(X_raw, axis=0)
        self.x_mean = col_means.astype(np.float32)
        self.x_std = (np.nanstd(X_raw, axis=0) + 1e-5).astype(np.float32)
        X_clean = np.where(np.isnan(X_raw), self.x_mean[None, :], X_raw)
        X_norm = (X_clean - self.x_mean) / self.x_std

        self.model = _PolicyMLP(in_dim=X_norm.shape[1], out_dim=3)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        x_t = torch.from_numpy(X_norm)
        y_t = torch.from_numpy(Y_raw)

        self.model.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = self.model(x_t)
            loss = torch.mean((pred - y_t) ** 2)
            loss.backward()
            opt.step()
        self.model.eval()

    def step(self, state: DroneState) -> np.ndarray:
        assert self.model is not None, "Call fit_from_logs() first"
        row_df = pd.DataFrame([state_to_nav_features(state)])[NAV_FEATURE_COLS]
        x_raw = _encode_nav_dataframe_numeric(row_df)
        if self.impute_nans_at_test:
            x_raw = np.where(np.isnan(x_raw), self.x_mean[None, :], x_raw)
        x_norm = (x_raw - self.x_mean) / self.x_std

        with torch.no_grad():
            v_pred = self.model(torch.from_numpy(x_norm)).numpy()[0].astype(np.float64)

        # If un-imputed NaN sensor blackout hits a standard PyTorch MLP, outputs become NaN -> motors cut/fail!
        if np.isnan(v_pred).any():
            return np.zeros(4, dtype=np.float64)

        v_des = np.array(
            [
                np.clip(v_pred[0], -0.8, 2.35),
                np.clip(v_pred[1], -2.6, 2.6),
                np.clip(v_pred[2], -1.5, 1.8),
            ],
            dtype=np.float64,
        )
        acc_z_des, alpha_des = velocity_to_desired_body_kinematics(state, v_des, yaw_des=0.0)
        fz = TOTAL_MASS_KG * acc_z_des
        tau = INERTIA_DIAG * alpha_des
        return wrench_to_rotor_commands(fz, float(tau[0]), float(tau[1]), float(tau[2]))


class ClassicalSE3PIDBaseline:
    """Classical SE(3) + PID integral controller using fixed healthy actuator matrix B^-1."""

    def __init__(self, branch: int = 1) -> None:
        self.branch = branch
        self.reset_episode()

    def reset_episode(self) -> None:
        self.int_z = 0.0
        self.int_att = np.zeros(3, dtype=np.float64)

    def step(self, state: DroneState, control_dt: float) -> np.ndarray:
        if state.crashed:
            return np.zeros(4, dtype=np.float64)

        v_des = compute_desired_velocity(state, branch=self.branch)
        acc_z_des, alpha_des = velocity_to_desired_body_kinematics(state, v_des, yaw_des=0.0)

        # Standard slow PID integral action (tuned for wind trim, unable to identify/reallocate -58% single rotor loss)
        self.int_z = float(np.clip(self.int_z + (v_des[2] - state.vel[2]) * control_dt, -1.8, 1.8))
        fz = TOTAL_MASS_KG * (acc_z_des + 1.1 * self.int_z)
        tau = INERTIA_DIAG * alpha_des
        return wrench_to_rotor_commands(fz, float(tau[0]), float(tau[1]), float(tau[2]))
