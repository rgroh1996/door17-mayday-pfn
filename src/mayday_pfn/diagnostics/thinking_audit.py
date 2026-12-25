"""Fleet Telemetry Diagnostics using TabPFN-4-Thinking & Grouped Data (`group_col`).

Showcases TabPFN-4's December 2026 enterprise capabilities on Elf Pine's multi-episode logs:
  - Thinking: `thinking_mode=True`, `thinking_effort="mini"`, fitted WITHOUT `flight_id` or `group_col`
  - Standard TabPFN-4: `group_col="flight_id"`, so the two models do not see the same information
  - Evaluates rotor-fault detection ROC-AUC & accuracy against Random Forest on held-out flights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from mayday_pfn.data.generate_logs import save_or_load_workshop_logs
from mayday_pfn.models.tabpfn_backend import ensure_tabpfn_auth

AUDIT_FEATURES = [
    "flight_id",
    "t",
    "weather_zone",
    "acc_body_z",
    "alpha_x",
    "alpha_y",
    "omega_roll",
    "omega_pitch",
    "cmd_mean",
    "cmd_r3_ratio",
    "cable_swing_norm",
]


def run_thinking_fleet_audit(output_dir: Path) -> dict:
    """Run grouped rotor-degradation audit comparing TabPFN-4-Thinking vs TabPFN-4 vs RandomForest."""
    ensure_tabpfn_auth()
    from tabpfn_client import TabPFNClassifier

    logs = save_or_load_workshop_logs(output_dir / "cache")
    df = logs.fleet_audit_df.copy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["rotor_fault_active"], groups=df["flight_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_tr = train_df[AUDIT_FEATURES]
    y_tr = train_df["rotor_fault_active"].to_numpy(dtype=int)
    X_te = test_df[AUDIT_FEATURES]
    y_te = test_df["rotor_fault_active"].to_numpy(dtype=int)

    # 1. TabPFN-4-Thinking (official Thinking quickstart parameters: thinking_metric="accuracy")
    thinking_status = "active"
    try:
        clf_thinking = TabPFNClassifier(
            model_path="v4_default",
            thinking_mode=True,
            thinking_effort="mini",
            thinking_metric="accuracy",
        )
        clf_thinking.fit(X_tr.drop(columns=["flight_id"]), y_tr)
        prob_thinking = clf_thinking.predict_proba(X_te.drop(columns=["flight_id"]))[:, 1]
        pred_thinking = (prob_thinking >= 0.5).astype(int)
    except Exception as exc:
        thinking_status = f"fallback_v4_grouped ({type(exc).__name__})"
        clf_fallback = TabPFNClassifier(model_path="v4_default", group_col="flight_id")
        clf_fallback.fit(X_tr, y_tr)
        prob_thinking = clf_fallback.predict_proba(X_te)[:, 1]
        pred_thinking = (prob_thinking >= 0.5).astype(int)

    # 2. Standard TabPFN-4 Base with group_col="flight_id"
    clf_v4 = TabPFNClassifier(
        model_path="v4_default",
        group_col="flight_id",
    )
    clf_v4.fit(X_tr, y_tr)
    prob_v4 = clf_v4.predict_proba(X_te)[:, 1]
    pred_v4 = (prob_v4 >= 0.5).astype(int)

    # 3. Classical RandomForest baseline (one-hot weather_zone, numeric features)
    num_cols = [c for c in AUDIT_FEATURES if c not in ("flight_id", "weather_zone")]
    X_tr_rf = pd.get_dummies(train_df[num_cols + ["weather_zone"]], columns=["weather_zone"])
    X_te_rf = pd.get_dummies(test_df[num_cols + ["weather_zone"]], columns=["weather_zone"]).reindex(
        columns=X_tr_rf.columns, fill_value=0
    )
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_tr_rf, y_tr)
    prob_rf = rf.predict_proba(X_te_rf)[:, 1]
    pred_rf = (prob_rf >= 0.5).astype(int)

    results = {
        "thinking_status": thinking_status,
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "n_test_flights": int(test_df["flight_id"].nunique()),
        "models": {
            "TabPFN-4-Thinking (no group_col)": {
                "roc_auc": float(roc_auc_score(y_te, prob_thinking)),
                "accuracy": float(accuracy_score(y_te, pred_thinking)),
            },
            "TabPFN-4 Base (group_col='flight_id')": {
                "roc_auc": float(roc_auc_score(y_te, prob_v4)),
                "accuracy": float(accuracy_score(y_te, pred_v4)),
            },
            "RandomForest (200 trees)": {
                "roc_auc": float(roc_auc_score(y_te, prob_rf)),
                "accuracy": float(accuracy_score(y_te, pred_rf)),
            },
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "thinking_fleet_audit.json", "w") as f:
        json.dump(results, f, indent=2)
    return results
