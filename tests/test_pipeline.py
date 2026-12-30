import json
import sqlite3
import pandas as pd
import numpy as np
import pytest
from energy_forecast.demo import make_synthetic
from energy_forecast.quality import clean_hourly, daily_aggregation
from energy_forecast.features import build_features
from energy_forecast.model import fit_backtest
from energy_forecast.pipeline import run_pipeline
from energy_forecast.eia import fetch_eia

@pytest.fixture(scope="module")
def prepared():
    return clean_hourly(make_synthetic(100))[0]

def test_synthetic_is_labeled():
    x=make_synthetic(80)
    assert x.source.eq("SYNTHETIC_DEMO_NOT_EIA").all()

def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="Missing"):
        clean_hourly(pd.DataFrame({"timestamp_utc":["2025-01-01"]}))

def test_utc_alignment_and_missing_hour():
    x=make_synthetic(80).iloc[:5].drop(index=2)
    clean, report=clean_hourly(x)
    assert len(clean)==5 and report["missing_hours_inserted"]==1
    assert pd.isna(clean.loc[2,"demand_mw"])

def test_duplicate_identical_dedup():
    x=make_synthetic(80).iloc[:5]
    y=pd.concat([x,x.iloc[[0]]],ignore_index=True)
    _, rep=clean_hourly(y)
    assert rep["duplicate_rows_removed"] == 1

def test_conflicting_duplicates_rejected():
    x=make_synthetic(80).iloc[:5]
    dup=x.iloc[[0]].copy()
    dup.loc[dup.index[0],"demand_mw"] += 999
    with pytest.raises(ValueError,match="Conflicting"):
        clean_hourly(pd.concat([x,dup]))

def test_timezone_aware():
    x=make_synthetic(80).iloc[:4]
    clean,_=clean_hourly(x)
    assert str(clean.timestamp_utc.dt.tz)=="UTC"

def test_invalid_timestamp_rejected():
    x=make_synthetic(80).iloc[:4].copy()
    x["timestamp_utc"] = x["timestamp_utc"].astype(object)
    x.loc[0,"timestamp_utc"]="not a time"
    with pytest.raises(ValueError,match="Unparseable"):
        clean_hourly(x)

def test_out_of_range_is_marked_missing():
    x=make_synthetic(80).iloc[:5].copy()
    x.loc[1,"demand_mw"]=-1
    clean, report=clean_hourly(x)
    assert report["out_of_range_marked_missing"]==1 and pd.isna(clean.loc[1,"demand_mw"])

def test_daily_completeness(prepared):
    daily=daily_aggregation(prepared)
    assert daily["is_complete_utc_day"].all()

def test_lags_not_current_target(prepared):
    feat=build_features(prepared)
    assert feat.loc[200,"lag_24h"]==pytest.approx(feat.loc[176,"demand_mw"])
    assert feat.loc[200,"lag_168h"]==pytest.approx(feat.loc[32,"demand_mw"])

def test_weekend_calendar(prepared):
    feat=build_features(prepared)
    assert set(feat["is_weekend"].unique()) == {0,1}

def test_missing_history_not_imputed(prepared):
    x=prepared.copy()
    x.loc[10,"demand_mw"]=np.nan
    f=build_features(x)
    assert pd.isna(f.loc[34,"lag_24h"])

def test_model_benchmark_chronological(prepared):
    pred, report=fit_backtest(prepared,test_days=14,validation_days=7)
    assert len(pred)>=24*7 and report["train_last_utc"] < report["test_first_utc"]
    assert all(v["MAE_MW"]>0 for v in report["models"].values())

def test_tiny_history_rejected():
    x=clean_hourly(make_synthetic(80))[0].iloc[:150]
    with pytest.raises(ValueError,match="Insufficient"):
        fit_backtest(x,test_days=14,validation_days=7)

def test_eia_key_required(monkeypatch):
    monkeypatch.delenv("EIA_API_KEY",raising=False)
    with pytest.raises(ValueError,match="EIA_API_KEY"):
        fetch_eia("2025-01-01T00","2025-01-02T00")

def test_eia_api_response_mock():
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"response":{"total":2,"data":[{"period":"2025-01-01T00","value":"80000","respondent":"PJM","type":"D"},
                                                     {"period":"2025-01-01T01","value":"82000","respondent":"PJM","type":"D"}]}}
    class Session:
        def get(self, url, params=None, timeout=0):
            assert params["facets[type][]"]=="D"
            return Response()
    data=fetch_eia("2025-01-01T00","2025-01-01T01",api_key="test",session=Session())
    assert len(data)==2 and data.demand_mw.sum()==162000

def test_wrong_eia_series_rejected():
    with pytest.raises(ValueError,match="scope is PJM"):
        fetch_eia("2025-01-01T00","2025-01-02T00",respondent="MISO",api_key="test")

def test_pipeline_writes_artifacts_and_database(tmp_path):
    report=run_pipeline(out_dir=tmp_path)
    assert report["synthetic"]
    assert (tmp_path/"dashboard"/"forecast.html").exists()
    assert (tmp_path/"data"/"model_ready_features.csv").exists()
    assert (tmp_path/"reports"/"metrics.json").exists()
    con=sqlite3.connect(tmp_path/"demand.sqlite")
    assert con.execute("select count(*) from demand_hourly").fetchone()[0]==240*24
    con.close()
