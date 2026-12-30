import numpy as np
import pandas as pd
import pytest
from energy_forecast.demo import make_synthetic
from energy_forecast.quality import clean_hourly
from energy_forecast.day_ahead import make_day_ahead_features, backtest_day_ahead

@pytest.fixture(scope='module')
def clean():
    return clean_hourly(make_synthetic(150))[0]

def test_timestamp_and_issuance_horizons(clean):
    x = make_day_ahead_features(clean).iloc[240:480]
    age = (x.timestamp_utc - x.forecast_issue_utc).dt.total_seconds() / 3600
    assert age.min() == 24 and age.max() == 47
    assert (x.last_observation_utc < x.forecast_issue_utc).all()

def test_last_available_feature_is_issue_minus_one_hour(clean):
    x = make_day_ahead_features(clean)
    index = dict(zip(x.timestamp_utc, x.demand_mw))
    for i in (360, 361, 375, 376):
        row = x.iloc[i]
        assert row.last_available_mw == pytest.approx(index[row.last_observation_utc])

def test_future_changes_do_not_change_prior_issued_features(clean):
    data = clean.copy()
    earlier = make_day_ahead_features(data)
    issue = earlier.iloc[360].forecast_issue_utc
    modified = data.copy()
    # Change every observation at/after the forecast issue time.
    modified.loc[modified.timestamp_utc >= issue, 'demand_mw'] += 50000
    later = make_day_ahead_features(modified)
    left = earlier[earlier.forecast_issue_utc == issue].reset_index(drop=True)
    right = later[later.forecast_issue_utc == issue].reset_index(drop=True)
    from energy_forecast.day_ahead import PREDICTORS
    pd.testing.assert_frame_equal(left[PREDICTORS], right[PREDICTORS])

def test_day_ahead_holdout_is_24_hour_blocks(clean):
    predictions, report = backtest_day_ahead(clean, test_days=14, validation_days=7)
    assert report['test_rows'] == 14*24
    assert report['validation_rows'] == 7*24
    assert predictions.groupby('forecast_issue_utc').size().eq(24).all()
    assert (predictions.last_observation_utc < predictions.forecast_issue_utc).all()

def test_model_and_baselines_have_same_nonmissing_scoring_rows(clean):
    p, result = backtest_day_ahead(clean, test_days=14, validation_days=7)
    assert not p[['demand_mw', 'seasonal_naive_mw', 'two_day_naive_mw', 'ml_forecast_mw']].isna().any().any()
    assert all(v['MAE_MW'] >= 0 for v in result['models'].values())

def test_missing_day_is_rejected_when_in_test_window(clean):
    x=clean.copy()
    x.loc[len(x)-4,'demand_mw']=np.nan
    with pytest.raises(ValueError,match='Insufficient consecutive complete days'):
        backtest_day_ahead(x, test_days=14, validation_days=7)

def test_airflow_dag_python_compiles():
    from pathlib import Path
    compile(Path('dags/pjm_pipeline_dag.py').read_text(), 'pjm_pipeline_dag.py', 'exec')
