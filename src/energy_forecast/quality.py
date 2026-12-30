"""Quality checks with explicit, auditable treatment of unusual records."""
from __future__ import annotations
import json
import pandas as pd
import numpy as np

REQUIRED = {"timestamp_utc", "demand_mw"}


def clean_hourly(raw: pd.DataFrame, *, min_mw: float = 1000, max_mw: float = 300000,
                 max_gap_hours: int = 2) -> tuple[pd.DataFrame, dict]:
    if not REQUIRED.issubset(raw.columns):
        raise ValueError(f"Missing required columns: {sorted(REQUIRED - set(raw.columns))}")
    if raw.empty:
        raise ValueError("Demand data is empty")
    data = raw.copy()
    data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], utc=True, errors="coerce", format="mixed")
    if data["timestamp_utc"].isna().any():
        raise ValueError("Unparseable timestamps; refusing to guess timezone")
    data["demand_mw"] = pd.to_numeric(data["demand_mw"], errors="coerce")
    data = data.sort_values("timestamp_utc")
    duplicates = int(data["timestamp_utc"].duplicated().sum())
    # Conflicting duplicate measurements are not resolved automatically.
    for _, g in data[data.duplicated("timestamp_utc", keep=False)].groupby("timestamp_utc"):
        if g["demand_mw"].dropna().nunique() > 1:
            raise ValueError("Conflicting duplicate timestamp values; investigate source data")
    data = data.drop_duplicates("timestamp_utc", keep="last").set_index("timestamp_utc")
    invalid = data["demand_mw"].notna() & ~data["demand_mw"].between(min_mw, max_mw)
    outliers = int(invalid.sum())
    data.loc[invalid, "demand_mw"] = np.nan
    full_index = pd.date_range(data.index.min(), data.index.max(), freq="h", tz="UTC")
    missing_hours = int(len(full_index) - len(data))
    data = data.reindex(full_index)
    before_missing = data["demand_mw"].isna().copy()
    # No fill across holdout boundaries: interpolation is intentionally not used.
    # Missing values preserved and excluded from model train/evaluation.
    data.index.name = "timestamp_utc"
    data["is_missing_or_invalid"] = before_missing
    data["is_observed"] = ~before_missing
    report = {"rows_input": int(len(raw)), "duplicate_rows_removed": duplicates,
              "out_of_range_marked_missing": outliers, "missing_hours_inserted": missing_hours,
              "missing_or_invalid_total": int(before_missing.sum()),
              "hours_after_alignment": int(len(data)), "timezone": "UTC",
              "missing_policy": "no imputation; exclude missing targets during training and scoring",
              "thresholds_mw": [min_mw, max_mw], "max_gap_hours_metadata": max_gap_hours}
    return data.reset_index(), report


def daily_aggregation(hourly: pd.DataFrame) -> pd.DataFrame:
    x = hourly.copy()
    x["timestamp_utc"] = pd.to_datetime(x["timestamp_utc"], utc=True)
    x = x.set_index("timestamp_utc")
    result = x["demand_mw"].resample("D").agg(["mean", "max", "min", "count"])
    result.columns = ["mean_demand_mw", "peak_demand_mw", "min_demand_mw", "observed_hours"]
    result["is_complete_utc_day"] = result["observed_hours"] == 24
    return result.reset_index()
