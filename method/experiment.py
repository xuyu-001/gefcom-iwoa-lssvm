from __future__ import annotations

import hashlib

import json

import platform

import sys

import time

from concurrent.futures import ProcessPoolExecutor, as_completed

from dataclasses import dataclass

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd

from .data import build_supervised, chronological_split, load_series_csv

from .lssvm import LSSVMRegressor

from .metrics import regression_metrics

from .scaling import StandardScaler


@dataclass(slots=True)
class PreparedExperiment:
    x_raw: np.ndarray
    y: np.ndarray
    timestamps: pd.DatetimeIndex
    train_idx: np.ndarray
    validation_idx: np.ndarray
    test_idx: np.ndarray
    feature_scaler: StandardScaler
    target_scaler: StandardScaler

def _bounds_to_parameters(
    normalized_position: np.ndarray,
    gamma_bounds: list[float],
    sigma_bounds: list[float],
) -> tuple[float, float]:
    lower = np.log10(np.asarray([gamma_bounds[0], sigma_bounds[0]], dtype=float))
    upper = np.log10(np.asarray([gamma_bounds[1], sigma_bounds[1]], dtype=float))
    position = np.asarray(normalized_position, dtype=float)
    actual = np.power(10.0, position * (upper - lower) + lower)
    return float(actual[0]), float(actual[1])

def _prepare_data(config: dict[str, Any]) -> PreparedExperiment:
    data_cfg = config["dataset"]
    frame = load_series_csv(
        data_cfg["path"],
        time_col=data_cfg["time_col"],
        load_col=data_cfg["load_col"],
        timestamp_format=data_cfg.get("timestamp_format"),
        keep_gaps=bool(data_cfg.get("keep_gaps", False)),
        max_gap_interpolate=int(data_cfg.get("max_gap_interpolate", 3)),
        extra_cols=tuple(data_cfg.get("extra_cols", [])),
    )
    feature_cfg = config["features"]
    _, x_raw, y, timestamps = build_supervised(
        frame,
        lags=int(feature_cfg["lags"]),
        rolling_windows=tuple(int(v) for v in feature_cfg["rolling_windows"]),
        include_calendar=bool(feature_cfg.get("include_calendar", True)),
        exog_cols=tuple(feature_cfg.get("exog_cols", [])),
    )
    split_cfg = config["split"]
    if split_cfg.get("validation_start") and split_cfg.get("test_start"):
        validation_start = pd.Timestamp(split_cfg["validation_start"])
        test_start = pd.Timestamp(split_cfg["test_start"])
        test_end = pd.Timestamp(
            split_cfg.get("test_end", timestamps[-1])
        )
        train_idx = np.flatnonzero(timestamps < validation_start)
        validation_idx = np.flatnonzero(
            (timestamps >= validation_start) & (timestamps < test_start)
        )
        test_idx = np.flatnonzero(
            (timestamps >= test_start) & (timestamps <= test_end)
        )
        if min(len(train_idx), len(validation_idx), len(test_idx)) == 0:
            raise ValueError("The configured time-based split produced an empty set")
    else:
        train_idx, validation_idx, test_idx = chronological_split(
            len(y),
            train_ratio=float(split_cfg["train_ratio"]),
            validation_ratio=float(split_cfg["validation_ratio"]),
            test_ratio=float(split_cfg["test_ratio"]),
        )
    feature_scaler = StandardScaler().fit(x_raw[train_idx])
    target_scaler = StandardScaler().fit(y[train_idx].reshape(-1, 1))
    return PreparedExperiment(
        x_raw=x_raw,
        y=y,
        timestamps=timestamps,
        train_idx=train_idx,
        validation_idx=validation_idx,
        test_idx=test_idx,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )

def _make_search_objective(
    prepared: PreparedExperiment,
    config: dict[str, Any],
    seed_offset: int,
):
    del seed_offset  # Kept in the signature for future per-objective caching.
    lssvm_cfg = config["lssvm"]
    max_search_train = int(lssvm_cfg["max_search_train"])
    search_idx = prepared.train_idx[-max_search_train:]
    cv_folds = int(lssvm_cfg.get("search_cv_folds", 1))
    if cv_folds < 1:
        raise ValueError("search_cv_folds must be at least 1")

    if cv_folds == 1:
        fit_splits = [(search_idx, prepared.validation_idx)]
    else:
        chunk_size = len(search_idx) // (cv_folds + 1)
        if chunk_size < 40:
            raise ValueError(
                "Search segment is too small for the requested blocked CV folds"
            )
        fit_splits = []
        for fold in range(cv_folds):
            train_end = chunk_size * (fold + 1)
            validation_end = chunk_size * (fold + 2)
            fit_splits.append(
                (search_idx[:train_end], search_idx[train_end:validation_end])
            )

    def objective(position: np.ndarray) -> float:
        gamma, sigma = _bounds_to_parameters(
            position,
            lssvm_cfg["gamma_bounds"],
            lssvm_cfg["sigma_bounds"],
        )
        model = LSSVMRegressor(
            gamma=gamma,
            sigma=sigma,
            feature_scaler=prepared.feature_scaler,
            target_scaler=prepared.target_scaler,
        )
        fold_errors: list[float] = []
        try:
            for fit_idx, validation_idx in fit_splits:
                prediction = model.fit(
                    prepared.x_raw[fit_idx], prepared.y[fit_idx]
                ).predict(prepared.x_raw[validation_idx])
                fold_errors.append(
                    float(
                        np.sqrt(
                            np.mean(
                                np.square(
                                    prepared.y[validation_idx] - prediction
                                )
                            )
                        )
                    )
                )
            # Penalize parameters that are accurate only on one temporal block.
            return float(np.mean(fold_errors) + 0.25 * np.std(fold_errors))
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            return float("inf")

    return objective

def _fit_evaluate(
    prepared: PreparedExperiment,
    config: dict[str, Any],
    gamma: float,
    sigma: float,
) -> tuple[np.ndarray, LSSVMRegressor, np.ndarray, np.ndarray]:
    max_final_train = int(config["lssvm"]["max_final_train"])
    if bool(config["lssvm"].get("refit_on_train_validation", False)):
        fit_pool = np.concatenate((prepared.train_idx, prepared.validation_idx))
    else:
        fit_pool = prepared.train_idx
    train_idx = fit_pool[-max_final_train:]
    test_idx = prepared.test_idx
    model = LSSVMRegressor(
        gamma=gamma,
        sigma=sigma,
        feature_scaler=prepared.feature_scaler,
        target_scaler=prepared.target_scaler,
    )
    model.fit(prepared.x_raw[train_idx], prepared.y[train_idx])
    prediction = model.predict(prepared.x_raw[test_idx])
    return prediction, model, prepared.y[test_idx], test_idx
