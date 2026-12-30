"""Forecast features available at prediction time; no contemporaneous target leakage."""
import pandas as pd

LAGS = (24, 48, 168)


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    df = clean.sort_values("timestamp_utc").copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    if df["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate hours before feature generation")
    if len(df) > 1 and not df["timestamp_utc"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly index must be complete before creating lags")
    utc = df["timestamp_utc"]
    # US/Eastern is used for market calendar patterns; UTC remains the unique record key.
    eastern = utc.dt.tz_convert("America/New_York")
    df["hour_et"] = eastern.dt.hour
    df["day_of_week_et"] = eastern.dt.dayofweek
    df["month_et"] = eastern.dt.month
    df["is_weekend"] = (df["day_of_week_et"] >= 5).astype(int)
    for lag in LAGS:
        df[f"lag_{lag}h"] = df["demand_mw"].shift(lag)
    # shift(24) is known from day before. Rolling over strictly preceding observations.
    df["rolling_mean_prev_24h"] = df["demand_mw"].shift(24).rolling(24, min_periods=24).mean()
    df["rolling_mean_prev_7d"] = df["demand_mw"].shift(24).rolling(168, min_periods=168).mean()
    return df

FEATURES = ["hour_et", "day_of_week_et", "month_et", "is_weekend", "lag_24h", "lag_48h", "lag_168h", "rolling_mean_prev_24h", "rolling_mean_prev_7d"]
