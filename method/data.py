from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_load(
    n_hours: int = 24 * 180,
    *,
    start: str = "2024-01-01",
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate a clearly synthetic hourly series for code-path smoke tests.

    The generated data must not be used as empirical performance evidence.
    """
    if n_hours < 24 * 14:
        raise ValueError("Use at least 14 days of hourly data")
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start, periods=n_hours, freq="h")
    hour = timestamps.hour.to_numpy()
    weekday = timestamps.day_of_week.to_numpy()
    day_of_year = timestamps.day_of_year.to_numpy()

    daily = 1800.0 + 520.0 * np.sin(2.0 * np.pi * (hour - 7.0) / 24.0)
    morning = 260.0 * np.exp(-0.5 * ((hour - 9.0) / 1.7) ** 2)
    evening = 390.0 * np.exp(-0.5 * ((hour - 19.0) / 2.2) ** 2)
    weekly = np.where(weekday >= 5, -240.0, 0.0)
    seasonal = 180.0 * np.sin(2.0 * np.pi * (day_of_year - 20.0) / 365.25)
    trend = 0.06 * np.arange(n_hours)
    noise = rng.normal(0.0, 75.0, size=n_hours)
    spikes = np.zeros(n_hours)
    spike_idx = rng.choice(n_hours, size=max(3, n_hours // 700), replace=False)
    spikes[spike_idx] = rng.normal(0.0, 300.0, size=spike_idx.size)
    load = daily + morning + evening + weekly + seasonal + trend + noise + spikes
    load = np.maximum(load, 250.0)
    return pd.DataFrame({"timestamp": timestamps, "load_mw": load})


def write_synthetic_load(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic_load(**kwargs).to_csv(path, index=False)
    return path


def load_series_csv(
    path: str | Path,
    *,
    time_col: str = "timestamp",
    load_col: str = "load_mw",
    timestamp_format: str | None = None,
    keep_gaps: bool = False,
    max_gap_interpolate: int = 3,
    extra_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Create the demo with "
            "`python -m loadforecast.cli make-demo`, or pass a real CSV."
        )
    frame = pd.read_csv(path)
    requested_columns = [time_col, load_col, *extra_cols]
    missing = set(requested_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame[requested_columns].copy()
    frame[time_col] = pd.to_datetime(frame[time_col], format=timestamp_format)
    frame[load_col] = pd.to_numeric(frame[load_col], errors="coerce")
    for column in extra_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.rename(columns={time_col: "timestamp", load_col: "load_mw"})
    frame = frame.sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp", keep="last")
    frame = frame.set_index("timestamp").asfreq("h")
    if max_gap_interpolate > 0:
        frame["load_mw"] = frame["load_mw"].interpolate(
            method="time",
            limit=max_gap_interpolate,
            limit_direction="both",
        )
        for column in extra_cols:
            frame[column] = frame[column].interpolate(
                method="time",
                limit=max_gap_interpolate,
                limit_direction="both",
            )
    if not keep_gaps:
        frame = frame.dropna()
    if frame["load_mw"].notna().sum() < 24 * 30:
        raise ValueError(
            "At least 30 days of hourly observations are required after cleaning"
        )
    return frame.reset_index()


def build_supervised(
    frame: pd.DataFrame,
    *,
    lags: int = 24,
    rolling_windows: tuple[int, ...] = (24, 168),
    include_calendar: bool = True,
    exog_cols: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    if lags < 1:
        raise ValueError("lags must be positive")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    load = frame["load_mw"].astype(float)
    features = pd.DataFrame(index=frame.index)

    for lag in range(1, lags + 1):
        features[f"lag_{lag}"] = load.shift(lag)

    history = load.shift(1)
    for window in rolling_windows:
        if window < 2:
            raise ValueError("rolling windows must be at least 2")
        features[f"roll_mean_{window}"] = history.rolling(window).mean()
        features[f"roll_std_{window}"] = history.rolling(window).std()
        features[f"roll_min_{window}"] = history.rolling(window).min()
        features[f"roll_max_{window}"] = history.rolling(window).max()

    for column in exog_cols:
        if column not in frame.columns:
            raise ValueError(f"Missing exogenous column: {column}")
        exogenous = frame[column].astype(float)
        for lag in (1, 2, 3):
            features[f"{column}_lag_{lag}"] = exogenous.shift(lag)
        features[f"{column}_roll_mean_24"] = exogenous.shift(1).rolling(24).mean()
        features[f"{column}_roll_std_24"] = exogenous.shift(1).rolling(24).std()

    if include_calendar:
        timestamps = frame["timestamp"]
        hour = timestamps.dt.hour.to_numpy()
        weekday = timestamps.dt.dayofweek.to_numpy()
        month = timestamps.dt.month.to_numpy()
        features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        features["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
        features["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
        features["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
        features["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)
        features["is_weekend"] = (weekday >= 5).astype(float)

    target = load.to_numpy(dtype=float)
    valid = (
        features.notna().all(axis=1).to_numpy()
        & np.isfinite(target)
    )
    x = features.loc[valid].to_numpy(dtype=float)
    y = target[valid]
    timestamps = pd.DatetimeIndex(frame.loc[valid, "timestamp"])
    return features.loc[valid].reset_index(drop=True), x, y, timestamps


def chronological_split(
    n_samples: int,
    *,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isclose(train_ratio + validation_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1")
    if min(train_ratio, validation_ratio, test_ratio) <= 0:
        raise ValueError("Split ratios must be positive")
    n_train = int(n_samples * train_ratio)
    n_validation = int(n_samples * validation_ratio)
    n_test = n_samples - n_train - n_validation
    if min(n_train, n_validation, n_test) < 24:
        raise ValueError("Each split must contain at least 24 supervised samples")
    return (
        np.arange(0, n_train),
        np.arange(n_train, n_train + n_validation),
        np.arange(n_train + n_validation, n_samples),
    )
