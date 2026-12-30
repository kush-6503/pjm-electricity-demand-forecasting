"""Deterministic synthetic PJM-shaped dataset. Never represents real EIA observations."""
import numpy as np
import pandas as pd


def make_synthetic(n_days: int = 240, seed: int = 21) -> pd.DataFrame:
    if n_days < 80:
        raise ValueError("At least 80 days required for training and holdouts")
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01T00:00:00Z", periods=n_days*24, freq="h")
    local = times.tz_convert("America/New_York")
    hours = local.hour.to_numpy()
    dow = local.dayofweek.to_numpy()
    doy = local.dayofyear.to_numpy()
    weekly = np.where(dow >= 5, -5500, 0)
    daily = 11500 * np.sin(2*np.pi*(hours-7)/24)
    seasons = 11000 * np.cos(2*np.pi*(doy-20)/365)
    noise = rng.normal(0, 1500, len(times))
    load = 91000 + daily + seasons + weekly + noise
    return pd.DataFrame({"timestamp_utc": times, "demand_mw": load.round(2),
                         "source": "SYNTHETIC_DEMO_NOT_EIA", "market": "PJM-SIMULATED", "data_type": "actual-simulated"})
