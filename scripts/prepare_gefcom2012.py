from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()
RAW = ROOT / "data/raw/gefcom2012/GEFCOM2012_Data/Load"
OUTPUT = ROOT / "data/processed/gefcom2012"
ARCHIVE = ROOT / "data/raw/gefcom2012/GEFCOM2012_Data.zip"

HOURS = [f"h{i}" for i in range(1, 25)]


def numeric_hour_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in HOURS:
        result[column] = pd.to_numeric(
            result[column].astype(str).str.replace(",", "", regex=False),
            errors="coerce",
        )
    return result


def wide_to_long_system(frame: pd.DataFrame, zone_id: int) -> pd.Series:
    selected = frame.loc[frame["zone_id"] == zone_id].copy()
    selected["date"] = pd.to_datetime(selected[["year", "month", "day"]])
    long = selected.melt(
        id_vars=["date"],
        value_vars=HOURS,
        var_name="hour_column",
        value_name="load_mw",
    )
    long["hour"] = long["hour_column"].str[1:].astype(int) - 1
    long["timestamp"] = long["date"] + pd.to_timedelta(long["hour"], unit="h")
    return long.set_index("timestamp")["load_mw"].sort_index()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    history = numeric_hour_columns(pd.read_csv(RAW / "Load_history.csv"))
    solution = numeric_hour_columns(pd.read_csv(RAW / "Load_solution.csv"))
    temperature_history = numeric_hour_columns(
        pd.read_csv(RAW / "temperature_history.csv")
    )
    temperature_solution = pd.read_csv(RAW / "temperature_solution.csv")

    if sorted(history["zone_id"].unique()) != list(range(1, 21)):
        raise ValueError("Expected load zones 1-20 in Load_history.csv")
    if 21 not in set(solution["zone_id"]):
        raise ValueError("Expected zone_id=21 system load in Load_solution.csv")

    history_long = history.melt(
        id_vars=["zone_id", "year", "month", "day"],
        value_vars=HOURS,
        var_name="hour_column",
        value_name="load_mw",
    )
    history_long["date"] = pd.to_datetime(
        history_long[["year", "month", "day"]]
    )
    history_long["hour"] = history_long["hour_column"].str[1:].astype(int) - 1
    history_long["timestamp"] = (
        history_long["date"] + pd.to_timedelta(history_long["hour"], unit="h")
    )
    history_system = (
        history_long.groupby("timestamp", as_index=True)["load_mw"]
        .sum(min_count=20)
        .sort_index()
    )
    zones_dir = OUTPUT / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    history_end = pd.Timestamp("2008-06-30 05:00:00")
    history_index = pd.date_range(
        history_system.index.min(), history_end, freq="h"
    )
    zone_files: dict[str, str] = {}
    for zone_id, group in history_long.groupby("zone_id"):
        zone_series = (
            group.groupby("timestamp")["load_mw"]
            .first()
            .sort_index()
            .reindex(history_index)
            / 1000.0
        )
        zone_path = zones_dir / f"zone_{int(zone_id):02d}.csv"
        zone_frame = zone_series.rename("load_mw").reset_index()
        zone_frame.columns = ["timestamp", "load_mw"]
        zone_frame.to_csv(zone_path, index=False)
        zone_files[str(int(zone_id))] = str(zone_path)

    solution_system = wide_to_long_system(solution, 21)
    solution_weights = solution.loc[solution["zone_id"] == 21, ["year", "month", "day", "weight"]]
    forecast_days = pd.to_datetime(
        solution_weights.loc[solution_weights["weight"] == 160, ["year", "month", "day"]]
    )
    forecast_start = forecast_days.min()
    forecast_end = forecast_days.max() + pd.Timedelta(hours=23)
    forecast_mask = (solution_system.index >= forecast_start) & (
        solution_system.index <= forecast_end
    )
    forecast_actual = solution_system.loc[forecast_mask]
    if len(forecast_actual) != 168:
        raise ValueError(
            f"Expected 168 official forecast-week hours, received {len(forecast_actual)}"
        )

    full_index = pd.date_range(history_system.index.min(), forecast_end, freq="h")
    combined = history_system.reindex(full_index)
    overlap = combined.index.intersection(forecast_actual.index)
    combined.loc[overlap] = forecast_actual.loc[overlap]
    combined = combined / 1000.0
    output_frame = combined.rename("load_mw").reset_index()
    output_frame.columns = ["timestamp", "load_mw"]

    temperature_long = temperature_history.melt(
        id_vars=["station_id", "year", "month", "day"],
        value_vars=HOURS,
        var_name="hour_column",
        value_name="temperature_f",
    )
    temperature_long["date"] = pd.to_datetime(
        temperature_long[["year", "month", "day"]]
    )
    temperature_long["hour"] = (
        temperature_long["hour_column"].str[1:].astype(int) - 1
    )
    temperature_long["timestamp"] = (
        temperature_long["date"]
        + pd.to_timedelta(temperature_long["hour"], unit="h")
    )
    temperature_mean = (
        temperature_long.groupby("timestamp")["temperature_f"]
        .mean()
        .sort_index()
    )
    temperature_solution["timestamp"] = pd.to_datetime(
        temperature_solution[["year", "month", "day"]]
    ) + pd.to_timedelta(temperature_solution["hour"], unit="h")
    temperature_solution_mean = (
        temperature_solution.groupby("timestamp")["T0_p1"].mean().sort_index()
    )
    temperature_full = temperature_mean.reindex(full_index)
    temperature_overlap = temperature_full.index.intersection(
        temperature_solution_mean.index
    )
    temperature_full.loc[temperature_overlap] = temperature_solution_mean.loc[
        temperature_overlap
    ]
    weather_frame = output_frame.copy()
    weather_frame["temperature_f"] = weather_frame["timestamp"].map(
        temperature_full
    )
    zone_weather_files: dict[str, str] = {}
    zone_station_map: dict[str, list[int]] = {}
    temperature_by_station = {
        int(station): group.set_index("timestamp")["temperature_f"]
        for station, group in temperature_long.groupby("station_id")
    }
    for zone_id in (14, 9, 12):
        zone_series = (
            history_long.loc[history_long["zone_id"] == zone_id]
            .set_index("timestamp")["load_mw"]
            .sort_index()
            / 1000.0
        )
        correlation_frame = pd.DataFrame({"load_mw": zone_series})
        for station_id, station_series in temperature_by_station.items():
            correlation_frame[f"station_{station_id}"] = station_series.reindex(
                correlation_frame.index
            )
        training_corr = correlation_frame.loc[
            correlation_frame.index < pd.Timestamp("2008-03-01")
        ].corr()["load_mw"]
        station_corr = training_corr.drop("load_mw").abs().sort_values(
            ascending=False
        )
        selected_stations = [
            int(column.split("_")[1]) for column in station_corr.index[:3]
        ]
        zone_station_map[str(zone_id)] = selected_stations
        selected_temperature = pd.concat(
            [
                temperature_by_station[station]
                for station in selected_stations
            ],
            axis=1,
        ).mean(axis=1)
        zone_weather = pd.DataFrame(
            {
                "timestamp": zone_series.index,
                "load_mw": zone_series.to_numpy(),
            }
        )
        zone_weather["temperature_f"] = zone_weather["timestamp"].map(
            selected_temperature
        )
        zone_weather_path = zones_dir / f"zone_{zone_id:02d}_weather.csv"
        zone_weather.to_csv(zone_weather_path, index=False)
        zone_weather_files[str(zone_id)] = str(zone_weather_path)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT / "system_load_2004_2008.csv"
    output_frame.to_csv(output_path, index=False)
    weather_path = OUTPUT / "system_load_temperature_2004_2008.csv"
    weather_frame.to_csv(weather_path, index=False)

    missing = output_frame["load_mw"].isna()
    missing_runs: list[dict] = []
    run_start: pd.Timestamp | None = None
    previous: pd.Timestamp | None = None
    for timestamp, is_missing in zip(output_frame["timestamp"], missing):
        if is_missing and run_start is None:
            run_start = timestamp
        if not is_missing and run_start is not None:
            missing_runs.append(
                {
                    "start": str(run_start),
                    "end": str(previous),
                    "hours": int((previous - run_start) / pd.Timedelta(hours=1)) + 1,
                }
            )
            run_start = None
        previous = timestamp
    if run_start is not None:
        missing_runs.append(
            {
                "start": str(run_start),
                "end": str(previous),
                "hours": int((previous - run_start) / pd.Timedelta(hours=1)) + 1,
            }
        )

    zone_solution_long = solution.loc[solution["zone_id"] <= 20].melt(
        id_vars=["zone_id", "year", "month", "day"],
        value_vars=HOURS,
        var_name="hour_column",
        value_name="load_mw",
    )
    zone_solution_long["date"] = pd.to_datetime(
        zone_solution_long[["year", "month", "day"]]
    )
    zone_solution_long["hour"] = (
        zone_solution_long["hour_column"].str[1:].astype(int) - 1
    )
    zone_solution_long["timestamp"] = (
        zone_solution_long["date"]
        + pd.to_timedelta(zone_solution_long["hour"], unit="h")
    )
    solution_sum = (
        zone_solution_long.groupby("timestamp")["load_mw"]
        .sum(min_count=20)
        .sort_index()
    )
    comparison = pd.concat(
        [solution_system.rename("system"), solution_sum.rename("sum_zones")],
        axis=1,
    ).dropna()
    consistency_error = (comparison["system"] - comparison["sum_zones"]).abs()

    archive_path = ARCHIVE
    metadata = {
        "source_zip": str(archive_path),
        "source_zip_sha256": file_hash(archive_path) if archive_path.exists() else None,
        "source_files": {
            "Load_history.csv": file_hash(RAW / "Load_history.csv"),
            "Load_solution.csv": file_hash(RAW / "Load_solution.csv"),
        },
        "history_rows": int(len(history)),
        "history_zones": sorted(int(v) for v in history["zone_id"].unique()),
        "history_hours_start": str(history_system.index.min()),
        "history_hours_end": str(history_system.index.max()),
        "available_history_hours": int(history_system.notna().sum()),
        "missing_history_hours": int(history_system.isna().sum()),
        "missing_runs": missing_runs,
        "official_forecast_week_start": str(forecast_start),
        "official_forecast_week_end": str(forecast_end),
        "official_forecast_week_hours": int(len(forecast_actual)),
        "system_load_range": [
            float(output_frame["load_mw"].min()),
            float(output_frame["load_mw"].max()),
        ],
        "source_load_unit": "kW",
        "output_load_unit": "MW",
        "unit_conversion": "load_mw = source_load_kw / 1000",
        "negative_values": int((output_frame["load_mw"] < 0).sum()),
        "zero_values": int((output_frame["load_mw"] == 0).sum()),
        "system_equals_zone_sum_max_abs_error": float(consistency_error.max()),
        "system_equals_zone_sum_mean_abs_error": float(consistency_error.mean()),
        "output_csv": str(output_path),
        "weather_csv": str(weather_path),
        "zone_files": zone_files,
        "zone_weather_files": zone_weather_files,
        "zone_station_map": zone_station_map,
        "temperature_stations": sorted(
            int(v) for v in temperature_history["station_id"].unique()
        ),
        "temperature_available_hours": int(temperature_full.notna().sum()),
        "temperature_missing_hours": int(temperature_full.isna().sum()),
        "temperature_unit": "degF",
        "notes": [
            "Historical system load is the hourly sum of zones 1-20.",
            "The eight official backcast weeks remain missing in training history.",
            "The official forecast week actuals come from Load_solution zone_id=21.",
            "Temperature is intentionally excluded from the first benchmark because zone-station mapping is not provided.",
            "The weather ablation uses the mean of all 11 stations as a system-level temperature proxy.",
            "The target is one-hour-ahead system load; the official forecast week is used only as the external test set.",
        ],
    }
    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output_path.resolve())
    print(
        "available",
        metadata["available_history_hours"],
        "missing",
        metadata["missing_history_hours"],
        "test",
        metadata["official_forecast_week_hours"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
