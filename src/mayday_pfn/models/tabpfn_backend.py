"""Unified TabPFN-4 (API) and TabPFN-3.5-Fast (Local GPU) pooled multi-output backend.

Implements:
  - Automatic safe credential loading from ~/.env via python-dotenv
  - Single-pass multi-target pooling ('duckpfn' trick) with per-channel target standardization
  - Native TabPFN-4 `fit_mode="fit_with_cache"`, `sample_weight`, and `label_reliability`
  - Full 4,992-bin `BarDistribution` decoding (`output_type="full"`): mean, median, mode,
    calibrated quantiles, posterior entropy, and explicit Left/Right bimodal peak extraction.
"""

from __future__ import annotations

import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax


def ensure_tabpfn_auth() -> None:
    """Load TABPFN_TOKEN from ~/.env or project .env without printing or leaking credentials."""
    home_env = Path.home() / ".env"
    if home_env.exists():
        load_dotenv(home_env, override=False)
    load_dotenv(override=False)

    token = os.environ.get("TABPFN_TOKEN")
    if token:
        from tabpfn_client import set_access_token

        set_access_token(token)


@dataclass
class BimodalAnalysis:
    """Extracted bimodal structure from a single target channel's BarDistribution."""

    grid: np.ndarray          # (M,) resampled physical value grid for HUD plotting
    density: np.ndarray       # (M,) normalized probability density p(y | x)
    mean: float
    median: float
    dominant_mode: float
    left_peak: float          # Peak with y > center (Left canyon dodge: +y)
    right_peak: float         # Peak with y < center (Right canyon dodge: -y)
    left_mass: float          # Posterior probability mass on y > 0
    right_mass: float         # Posterior probability mass on y <= 0
    bimodality_score: float   # [0, 1] score measuring how strongly split into two modes
    q10: float
    q50: float
    q85: float
    q90: float
    entropy: float


@dataclass
class PooledPrediction:
    """Multi-channel distributional prediction returned by PooledTabPFNRegressor."""

    mean: np.ndarray                       # (N, K)
    median: np.ndarray                     # (N, K)
    mode: np.ndarray                       # (N, K)
    quantiles: np.ndarray                  # (N, K, Q)
    channel_distributions: list[list[BimodalAnalysis]]  # [N][K]
    latency_ms: float


def analyze_bar_distribution(
    logits_1d: np.ndarray,
    borders_phys: np.ndarray,
    mean_val: float,
    median_val: float,
    mode_val: float,
    quants_1d: np.ndarray,
    grid_min: float = -3.2,
    grid_max: float = 3.2,
    grid_points: int = 160,
) -> BimodalAnalysis:
    """Convert raw TabPFN BarDistribution logits & bucket borders into physical density & bimodal peaks."""
    probs = softmax(np.asarray(logits_1d, dtype=np.float64))
    widths = np.maximum(np.diff(borders_phys), 1e-6)
    centers = 0.5 * (borders_phys[:-1] + borders_phys[1:])

    # Resample variable-width buckets onto a clean uniform physical grid for smooth peak detection & HUD plots
    grid = np.linspace(grid_min, grid_max, grid_points)
    idx = np.clip(np.searchsorted(borders_phys, grid, side="right") - 1, 0, len(probs) - 1)
    raw_density = probs[idx] / widths[idx]
    # Zero out grid regions outside border support
    out_mask = (grid < borders_phys[0]) | (grid > borders_phys[-1])
    raw_density[out_mask] = 0.0
    smooth_density = gaussian_filter1d(raw_density, sigma=2.0)
    area = float(np.trapezoid(smooth_density, grid))
    if area > 1e-8:
        smooth_density = smooth_density / area

    # Split posterior around 0.0 (canyon centerline) to measure Left (+y) vs Right (-y) modes
    pos_mask = centers > 0.12
    neg_mask = centers < -0.12
    left_mass = float(probs[centers > 0.0].sum())
    right_mass = float(probs[centers <= 0.0].sum())

    grid_pos = grid > 0.15
    grid_neg = grid < -0.15
    if grid_pos.any() and smooth_density[grid_pos].max() > 1e-6:
        left_peak = float(grid[grid_pos][int(np.argmax(smooth_density[grid_pos]))])
        peak_h_left = float(smooth_density[grid_pos].max())
    else:
        left_peak = max(mean_val, 0.25)
        peak_h_left = 0.0

    if grid_neg.any() and smooth_density[grid_neg].max() > 1e-6:
        right_peak = float(grid[grid_neg][int(np.argmax(smooth_density[grid_neg]))])
        peak_h_right = float(smooth_density[grid_neg].max())
    else:
        right_peak = min(mean_val, -0.25)
        peak_h_right = 0.0

    center_idx = int(np.argmin(np.abs(grid)))
    trough_h = float(smooth_density[center_idx])
    min_peak_h = min(peak_h_left, peak_h_right)
    sep = abs(left_peak - right_peak)

    # Bimodality score: high when BOTH Left and Right carry mass, are well separated, and have a center valley
    if min_peak_h > 1e-5 and sep > 0.75:
        valley_depth = np.clip(1.0 - trough_h / (min_peak_h + 1e-6), 0.0, 1.0)
        balance = 2.0 * min(left_mass, right_mass)  # 1.0 when 50/50 split
        bimodality_score = float(np.clip(valley_depth * balance, 0.0, 1.0))
    else:
        bimodality_score = 0.0

    # Differential entropy proxy
    nz = probs > 1e-12
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz] + 1e-12)))

    return BimodalAnalysis(
        grid=grid,
        density=smooth_density,
        mean=float(mean_val),
        median=float(median_val),
        dominant_mode=float(mode_val),
        left_peak=left_peak,
        right_peak=right_peak,
        left_mass=left_mass,
        right_mass=right_mass,
        bimodality_score=bimodality_score,
        q10=float(quants_1d[0]),
        q50=float(quants_1d[1]),
        q85=float(quants_1d[2]),
        q90=float(quants_1d[3]),
        entropy=entropy,
    )


class PooledTabPFNRegressor:
    """Multi-output TabPFN-4 (API) / TabPFN-3.5-Fast (GPU) wrapper with pooled single-pass inference."""

    QUANTILES = [0.10, 0.50, 0.85, 0.90]

    def __init__(
        self,
        backend: str = "tabpfn4",
        device: str = "auto",
        grid_bounds: tuple[float, float] = (-3.2, 3.2),
    ) -> None:
        if backend not in ("tabpfn4", "local_fast"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'tabpfn4' or 'local_fast'")
        self.backend = backend
        self.device = device
        self.grid_bounds = grid_bounds
        self.model = None
        self.k_outputs = 0
        self.feature_cols: list[str] = []
        self.y_mean = np.zeros(1)
        self.y_std = np.ones(1)
        self.call_latencies_ms: list[float] = []
        self.fit_count = 0

    def _create_estimator(self):
        if self.backend == "tabpfn4":
            ensure_tabpfn_auth()
            from tabpfn_client import TabPFNRegressor

            return TabPFNRegressor(
                model_path="v4_default",
                fit_mode="fit_with_cache",
            )
        else:
            import torch
            from tabpfn import TabPFNRegressor
            from tabpfn.constants import ModelVersion

            dev = self.device
            if dev == "auto":
                dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            return TabPFNRegressor.create_default_for_version(
                ModelVersion.V3_5_FAST,
                device=dev,
                n_estimators=1,
                fit_mode="fit_with_cache",
                random_state=0,
            )

    def _pool_dataframe(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """Repeat each input row K times and attach categorical 'target_channel' identifier."""
        n = len(X_df)
        repeated = X_df.loc[X_df.index.repeat(self.k_outputs)].reset_index(drop=True)
        repeated["target_channel"] = [f"ch_{c}" for _ in range(n) for c in range(self.k_outputs)]
        return repeated

    def _call_with_rate_limit_retry(self, fn, *args, **kwargs):
        """Automatically honor Prior Labs API [HTTP 429] Retry-In windows without crashing."""
        for attempt in range(5):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=".*Optional dependencies 'tabpfn' and 'torch' are required.*",
                    )
                    return fn(*args, **kwargs)
            except RuntimeError as exc:
                msg = str(exc)
                if "429" in msg or "Rate limit" in msg:
                    m = re.search(r"Retry in (\d+)\s*s", msg)
                    wait_s = (int(m.group(1)) + 3) if m else (15 * (attempt + 1))
                    print(f"      [TabPFN-4 API 60 req/min window] Sleeping {wait_s}s then resuming...")
                    time.sleep(wait_s)
                    continue
                raise
        return fn(*args, **kwargs)

    def fit(
        self,
        X_df: pd.DataFrame,
        Y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        label_reliability: np.ndarray | None = None,
    ) -> "PooledTabPFNRegressor":
        """Fit (and KV-cache) pooled multi-output table with optional TabPFN-4 row weights & reliability."""
        Y_arr = np.asarray(Y, dtype=np.float64)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        self.k_outputs = Y_arr.shape[1]
        self.feature_cols = list(X_df.columns)

        self.y_mean = np.average(Y_arr, axis=0, weights=sample_weight) if sample_weight is not None else Y_arr.mean(axis=0)
        y_var = (
            np.average((Y_arr - self.y_mean) ** 2, axis=0, weights=sample_weight)
            if sample_weight is not None
            else Y_arr.var(axis=0)
        )
        self.y_std = np.sqrt(y_var) + 1e-5
        Y_norm = ((Y_arr - self.y_mean) / self.y_std).reshape(-1)

        X_pooled = self._pool_dataframe(X_df[self.feature_cols])
        self.model = self._create_estimator()

        sw_pooled = np.repeat(np.asarray(sample_weight, dtype=np.float64), self.k_outputs) if sample_weight is not None else None
        lr_pooled = (
            np.repeat(np.asarray(label_reliability, dtype=np.float64), self.k_outputs)
            if label_reliability is not None
            else None
        )

        if self.backend == "tabpfn4" and (sw_pooled is not None or lr_pooled is not None):
            self._call_with_rate_limit_retry(
                self.model.fit,
                X_pooled,
                Y_norm,
                sample_weight=sw_pooled,
                label_reliability=lr_pooled,
            )
        else:
            self._call_with_rate_limit_retry(self.model.fit, X_pooled, Y_norm)

        self.fit_count += 1
        return self

    def predict_full(self, X_df: pd.DataFrame, analyze_distributions: bool = True) -> PooledPrediction:
        """Run 1 forward pass to obtain point estimates, quantiles, and full 4,992-bin BarDistribution."""
        assert self.model is not None, "Model must be fit before calling predict_full()"
        n = len(X_df)
        X_pooled = self._pool_dataframe(X_df[self.feature_cols])

        t0 = time.perf_counter()
        out = self._call_with_rate_limit_retry(
            self.model.predict,
            X_pooled,
            output_type="full",
            quantiles=list(self.QUANTILES),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(dt_ms)

        mean = np.asarray(out["mean"], dtype=np.float64).reshape(n, self.k_outputs) * self.y_std + self.y_mean
        median = np.asarray(out["median"], dtype=np.float64).reshape(n, self.k_outputs) * self.y_std + self.y_mean
        mode = np.asarray(out["mode"], dtype=np.float64).reshape(n, self.k_outputs) * self.y_std + self.y_mean

        raw_q = out["quantiles"]
        if isinstance(raw_q, list):
            # Local OSS tabpfn returns list[ndarray] of length Q
            q_stack = np.stack([np.asarray(qk, dtype=np.float64) for qk in raw_q], axis=-1)
        else:
            # tabpfn-client >= 0.11 returns ndarray of shape (N*K, Q)
            q_stack = np.asarray(raw_q, dtype=np.float64)
        quantiles = q_stack.reshape(n, self.k_outputs, len(self.QUANTILES))
        quantiles = quantiles * self.y_std[None, :, None] + self.y_mean[None, :, None]

        dists: list[list[BimodalAnalysis]] = []
        if analyze_distributions:
            raw_logits = out["logits"]
            if hasattr(raw_logits, "detach"):
                logits_np = raw_logits.detach().cpu().numpy()
            else:
                logits_np = np.asarray(raw_logits, dtype=np.float64)

            if "borders" in out:
                borders_norm = np.asarray(out["borders"], dtype=np.float64)
            else:
                crit = out["criterion"]
                borders_norm = crit.borders.detach().cpu().numpy().astype(np.float64)

            for i in range(n):
                row_dists: list[BimodalAnalysis] = []
                for k in range(self.k_outputs):
                    flat_idx = i * self.k_outputs + k
                    borders_phys = borders_norm * self.y_std[k] + self.y_mean[k]
                    row_dists.append(
                        analyze_bar_distribution(
                            logits_1d=logits_np[flat_idx],
                            borders_phys=borders_phys,
                            mean_val=float(mean[i, k]),
                            median_val=float(median[i, k]),
                            mode_val=float(mode[i, k]),
                            quants_1d=quantiles[i, k],
                            grid_min=self.grid_bounds[0],
                            grid_max=self.grid_bounds[1],
                        )
                    )
                dists.append(row_dists)

        return PooledPrediction(
            mean=mean,
            median=median,
            mode=mode,
            quantiles=quantiles,
            channel_distributions=dists,
            latency_ms=dt_ms,
        )

    def predict_mean(self, X_df: pd.DataFrame) -> np.ndarray:
        """Fast point-prediction path when full BarDistribution histograms aren't needed."""
        assert self.model is not None, "Model must be fit before calling predict_mean()"
        n = len(X_df)
        X_pooled = self._pool_dataframe(X_df[self.feature_cols])
        t0 = time.perf_counter()
        out = np.asarray(self._call_with_rate_limit_retry(self.model.predict, X_pooled), dtype=np.float64)
        self.call_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return out.reshape(n, self.k_outputs) * self.y_std + self.y_mean
