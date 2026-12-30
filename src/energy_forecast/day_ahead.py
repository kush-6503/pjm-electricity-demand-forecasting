"""UTC-day block forecasts issued 00:00 UTC the previous day.

Historical backtest assumes that EIA actuals up to the issue timestamp were
available then. EIA publication/revision latency is not modeled. The feature
set deliberately excludes all demand with timestamp >= forecast_issue_utc.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

PREDICTORS = [
    'hour_et', 'weekday_et', 'month_et', 'is_weekend',
    'same_hour_2d_ago', 'same_hour_3d_ago', 'same_hour_7d_ago',
    'last_available_mw', 'available_24h_mean', 'available_168h_mean',
]


def make_day_ahead_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Build a 24-hour block for each UTC day, using only known issue-time data."""
    x = clean.copy()
    x['timestamp_utc'] = pd.to_datetime(x['timestamp_utc'], utc=True)
    x = x.sort_values('timestamp_utc').reset_index(drop=True)
    if x['timestamp_utc'].duplicated().any():
        raise ValueError('Duplicate UTC hours')
    if not x.timestamp_utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Day-ahead feature construction requires a complete UTC hourly grid')
    t = x['timestamp_utc']
    target_day = t.dt.floor('D')
    hour = t.dt.hour
    issue = target_day - pd.Timedelta(days=1)
    # At 00:00 UTC on the preceding day, the most recent known actual
    # belongs to the preceding day at 23:00 UTC (25+h hours before target).
    age = (25 + hour).to_numpy()
    demand = x['demand_mw'].to_numpy(dtype='float64')
    pos = np.arange(len(x))

    def past_at_lag(lag):
        indices = pos - np.asarray(lag)
        values = np.full(len(x), np.nan)
        good = indices >= 0
        values[good] = demand[indices[good]]
        return values

    x['forecast_issue_utc'] = issue
    x['last_observation_utc'] = issue - pd.Timedelta(hours=1)
    x['last_available_mw'] = past_at_lag(age)
    x['same_hour_2d_ago'] = past_at_lag(48)
    x['same_hour_3d_ago'] = past_at_lag(72)
    x['same_hour_7d_ago'] = past_at_lag(168)
    # Shift the rolling statistic to the LAST known observation at issue.
    rolling24 = pd.Series(demand).rolling(24, min_periods=24).mean().to_numpy()
    rolling168 = pd.Series(demand).rolling(168, min_periods=168).mean().to_numpy()
    available_index = pos - age
    good = available_index >= 0
    for name, rolling in [('available_24h_mean', rolling24), ('available_168h_mean', rolling168)]:
        values = np.full(len(x), np.nan)
        values[good] = rolling[available_index[good]]
        x[name] = values
    et = t.dt.tz_convert('America/New_York')
    x['hour_et'] = et.dt.hour
    x['weekday_et'] = et.dt.dayofweek
    x['month_et'] = et.dt.month
    x['is_weekend'] = (et.dt.dayofweek >= 5).astype('int8')
    return x


def backtest_day_ahead(clean: pd.DataFrame, *, test_days=28, validation_days=14, seed=42):
    """Chronological training/validation/test; 24 predictions issued per UTC day.

    Requires complete, nonmissing target *days* so benchmark metrics are
    evaluated on exactly the same holdout hours across models.
    """
    if test_days < 7 or validation_days < 7:
        raise ValueError('At least seven validation and test days are required')
    feat = make_day_ahead_features(clean)
    first_day = feat['timestamp_utc'].dt.floor('D').min()
    last_day = feat['timestamp_utc'].dt.floor('D').max()
    # Exclude partial edge days, important when the EIA date range is not aligned.
    feat = feat[(feat['timestamp_utc'] >= first_day) & (feat['timestamp_utc'] < last_day + pd.Timedelta(days=1))].copy()
    complete = feat.groupby(feat['timestamp_utc'].dt.floor('D')).agg(
        hours=('timestamp_utc', 'size'), valid=('demand_mw', lambda s: s.notna().sum()))
    valid_days = complete.index[(complete.hours == 24) & (complete.valid == 24)]
    feat = feat[feat['timestamp_utc'].dt.floor('D').isin(valid_days)]
    feat = feat.dropna(subset=PREDICTORS + ['demand_mw'])
    # Recheck all 24 block hours still available after lag filtering.
    count = feat.groupby('forecast_issue_utc').size()
    feat = feat[feat.forecast_issue_utc.isin(count[count == 24].index)].copy()
    if feat.empty:
        raise ValueError('No complete days available after feature checks')
    # Anchor evaluation to the requested calendar window, never slide the
    # holdout backward to hide missing recent days.
    # The final UTC calendar day may be partial because the requested API end
    # timestamp is 00:00. Anchor on the last FULL calendar day, not a
    # one-hour edge day; gaps within full days are still rejected below.
    last = last_day if complete.loc[last_day, "hours"] == 24 else last_day - pd.Timedelta(days=1)
    test_start = last - pd.Timedelta(days=test_days-1)
    val_start = test_start - pd.Timedelta(days=validation_days)
    train = feat[feat.timestamp_utc < val_start]
    val = feat[(feat.timestamp_utc >= val_start) & (feat.timestamp_utc < test_start)]
    test = feat[feat.timestamp_utc >= test_start]
    if len(train) < 24*30 or len(val) != 24*validation_days or len(test) != 24*test_days:
        raise ValueError(f'Insufficient consecutive complete days: train={len(train)} val={len(val)} test={len(test)}')
    grid = [(4, 0.08), (8, 0.05), (12, 0.05)]
    best = None
    for leaves, lr in grid:
        m = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=leaves,
                                           learning_rate=lr, l2_regularization=1, random_state=seed)
        m.fit(train[PREDICTORS], train.demand_mw)
        score = mean_absolute_error(val.demand_mw, m.predict(val[PREDICTORS]))
        if best is None or score < best[0]:
            best = (score, leaves, lr)
    final = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=best[1],
                 learning_rate=best[2], l2_regularization=1, random_state=seed)
    tr = pd.concat([train,val], ignore_index=True)
    final.fit(tr[PREDICTORS], tr.demand_mw)
    p = test[['timestamp_utc', 'forecast_issue_utc', 'last_observation_utc', 'demand_mw']].copy()
    p['seasonal_naive_mw'] = test['same_hour_7d_ago'].to_numpy()
    p['two_day_naive_mw'] = test['same_hour_2d_ago'].to_numpy()
    p['ml_forecast_mw'] = final.predict(test[PREDICTORS])
    def scores(col):
        y, predicted = p.demand_mw.to_numpy(), p[col].to_numpy()
        return {'MAE_MW': round(float(mean_absolute_error(y,predicted)), 3),
                'RMSE_MW': round(float(np.sqrt(mean_squared_error(y,predicted))), 3)}
    report = {
        'design': '24 UTC hours of target day D forecast together at D-1 00:00 UTC',
        'horizon_hours': '24 to 47 inclusive',
        'source_latency_assumption': 'Actuals through issue - 1 hour assumed available; publication and revisions not reconstructed',
        'no_target_day_actual_features': True,
        'train_rows': len(train), 'validation_rows': len(val), 'test_rows': len(test),
        'train_last_utc': str(train.timestamp_utc.max()),
        'validation_last_utc': str(val.timestamp_utc.max()),
        'test_first_utc': str(test.timestamp_utc.min()),
        'selected_hyperparameters': {'max_leaf_nodes': best[1], 'learning_rate': best[2]},
        'validation_mae_mw': round(float(best[0]),3),
        'models': {'seasonal_naive': scores('seasonal_naive_mw'),
                   'two_day_naive': scores('two_day_naive_mw'),
                   'hist_gradient_boosting': scores('ml_forecast_mw')},
    }
    return p, report
