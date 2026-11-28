from __future__ import annotations

import warnings

import numpy as np


def _as_float_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true={true.shape}, y_pred={pred.shape}")
    if true.size == 0:
        raise ValueError("Metric inputs must not be empty")
    return true, pred


def mean_absolute_error(y_true, y_pred) -> float:
    true, pred = _as_float_arrays(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def root_mean_squared_error(y_true, y_pred) -> float:
    true, pred = _as_float_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean(np.square(true - pred))))


def mean_absolute_percentage_error(
    y_true,
    y_pred,
    *,
    eps: float = 1e-12,
    zero_policy: str = "drop",
) -> float:
    true, pred = _as_float_arrays(y_true, y_pred)
    mask = np.abs(true) > eps
    if not np.any(mask):
        warnings.warn("MAPE is undefined because all observations are zero.", RuntimeWarning)
        return float("nan")
    if zero_policy not in {"drop", "strict"}:
        raise ValueError("zero_policy must be 'drop' or 'strict'")
    if zero_policy == "strict" and np.any(~mask):
        raise ValueError("MAPE is undefined for zero observations")
    value = np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100.0
    return float(value)


def r2_score(y_true, y_pred) -> float:
    true, pred = _as_float_arrays(y_true, y_pred)
    denominator = float(np.sum(np.square(true - np.mean(true))))
    if denominator == 0.0:
        warnings.warn("R2 is undefined because the observed values are constant.", RuntimeWarning)
        return float("nan")
    return float(1.0 - np.sum(np.square(true - pred)) / denominator)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    true, pred = _as_float_arrays(y_true, y_pred)
    return {
        "mae": mean_absolute_error(true, pred),
        "rmse": root_mean_squared_error(true, pred),
        "mape": mean_absolute_percentage_error(true, pred),
        "r2": r2_score(true, pred),
        "n": int(true.size),
    }
