"""Regression tests for the locally exported EIA file workflow."""
import pandas as pd
import pytest
from energy_forecast.day_ahead import backtest_day_ahead
from energy_forecast.demo import make_synthetic
from energy_forecast.pipeline import run_pipeline
from energy_forecast.quality import clean_hourly


def test_local_eia_file_requires_input(tmp_path):
    with pytest.raises(ValueError, match="input"):
        run_pipeline(mode="eia-file", out_dir=tmp_path)


def test_partial_final_calendar_day_not_scored():
    raw = make_synthetic().iloc[:-23].copy()
    clean, _ = clean_hourly(raw)
    pred, report = backtest_day_ahead(clean)
    assert len(pred) == 28 * 24
    assert len(pred) == report["test_rows"]
    assert pd.to_datetime(pred.timestamp_utc, utc=True).dt.floor("D").nunique() == 28
