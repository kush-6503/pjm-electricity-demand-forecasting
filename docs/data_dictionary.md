# Dataset schema

| Column | Meaning | Unit/contract |
|---|---|---|
| timestamp_utc | UTC start-of-hour EIA period | ISO 8601, one row/hour |
| demand_mw | Reported hourly power demand | MW, nullable |
| source | `EIA-930` or `SYNTHETIC_DEMO_NOT_EIA` | Provenance |
| market | Balancing authority identifier | PJM or PJM-SIMULATED |
| is_missing_or_invalid | Missing observation or rejected sanity check | Boolean |
| is_observed | Valid original target | Boolean |
| hour_et | Clock-hour converted to America/New_York | 0–23 |
| lag_24h, lag_48h, lag_168h | Historical actual load | MW; never concurrent target |
| rolling_mean_prev_24h | Prior day's observed rolling mean | MW |
| rolling_mean_prev_7d | Previous 168 hours ending t−24 | MW |

`clean_hourly.csv` has a complete UTC hourly index. `daily.csv` summarizes UTC days and includes observed hour count. `predictions.csv` contains holdout actuals, two naive baselines and ML predictions. `metrics.json` records model evaluation, data provenance and quality checks.
