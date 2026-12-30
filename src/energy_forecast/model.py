"""Day-ahead-style historical backtest: predictions use <= t-24 actuals only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .features import build_features, FEATURES


def fit_backtest(clean: pd.DataFrame, *, test_days: int = 28, validation_days: int = 14,
                 seed: int = 42) -> tuple[pd.DataFrame, dict]:
    if test_days < 1 or validation_days < 1:
        raise ValueError("Both holdout windows must contain at least one day")
    features = build_features(clean)
    # Split by unique UTC timestamp; no shuffling or random train/test splits.
    cutoff_test = features["timestamp_utc"].max() - pd.Timedelta(days=test_days) + pd.Timedelta(hours=1)
    cutoff_val = cutoff_test - pd.Timedelta(days=validation_days)
    required = FEATURES + ["demand_mw"]
    usable = features.dropna(subset=required).copy()
    train = usable[usable.timestamp_utc < cutoff_val]
    val = usable[(usable.timestamp_utc >= cutoff_val) & (usable.timestamp_utc < cutoff_test)]
    test = usable[usable.timestamp_utc >= cutoff_test]
    if len(train) < 24 * 30 or len(val) < 24 * 7 or len(test) < 24 * 7:
        raise ValueError(f"Insufficient valid history: train={len(train)}, val={len(val)}, test={len(test)}")
    # Validation used to select regularization strength, not to score final performance.
    grid = [(4, 0.08), (8, 0.05), (12, 0.05)]
    best = None
    for leaves, lr in grid:
        candidate = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=leaves,
                    learning_rate=lr, l2_regularization=1, random_state=seed)
        candidate.fit(train[FEATURES], train["demand_mw"])
        score = mean_absolute_error(val["demand_mw"], candidate.predict(val[FEATURES]))
        if best is None or score < best[0]:
            best = (score, leaves, lr)
    combined = pd.concat([train, val], ignore_index=True)
    model = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=best[1],
                        learning_rate=best[2], l2_regularization=1, random_state=seed)
    model.fit(combined[FEATURES], combined["demand_mw"])
    predictions = test[["timestamp_utc", "demand_mw", "lag_168h", "lag_24h"]].copy()
    predictions["seasonal_naive_mw"] = predictions["lag_168h"]
    predictions["previous_day_mw"] = predictions["lag_24h"]
    predictions["ml_forecast_mw"] = model.predict(test[FEATURES])
    def metrics(p):
        y = predictions["demand_mw"].to_numpy()
        p = predictions[p].to_numpy()
        return {"MAE_MW": round(float(mean_absolute_error(y,p)), 3),
                "RMSE_MW": round(float(np.sqrt(mean_squared_error(y,p))), 3),
                "sMAPE_percent": round(float(np.mean(2 * np.abs(y-p)/(np.abs(y)+np.abs(p)+1e-8))*100), 3)}
    report = {"evaluation_method": "chronological holdout; no future actuals as prediction features",
              "forecast_assumption": "For each target hour, input demand observations are at least 24 hours old",
              "timezone": "UTC hourly index, Eastern calendar features", "train_rows": len(train),
              "validation_rows": len(val), "test_rows": len(test),
              "train_last_utc": str(train.timestamp_utc.max()),
              "validation_last_utc": str(val.timestamp_utc.max()),
              "test_first_utc": str(test.timestamp_utc.min()),
              "selected_hyperparameters": {"max_leaf_nodes": best[1], "learning_rate": best[2]},
              "validation_mae_mw": round(best[0], 3),
              "models": {"seasonal_naive": metrics("seasonal_naive_mw"),
                         "previous_day_naive": metrics("previous_day_mw"),
                         "hist_gradient_boosting": metrics("ml_forecast_mw")},
              "missing_target_policy": "complete target + all lag features required; no future interpolation"}
    return predictions, report
