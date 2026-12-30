# Real EIA-930 PJM demand: independent verification (2026-11-17)

## Source and query

Source: U.S. Energy Information Administration (EIA), API v2, Hourly Electric Grid Monitor, EIA-930, `electricity/rto/region-data`.

- Frequency: hourly UTC
- Facets: `respondent=PJM`, `type=D` (actual demand, not day-ahead demand forecast)
- Dates: `2025-01-01T00` through `2025-12-31T00` inclusive
- Sort: period descending; downloaded with offsets 0 and 5000
- The response reports the unit as **megawatthours** for an hourly interval; the project uses the numerically equivalent **average MW** over each one-hour observation interval.
- EIA API key not stored in this repository. Source export parts were supplied by the project owner and validated offline.

## Data quality

- Export Part 1: 5,000; Part 2: 3,737; merged: **8,737** rows.
- First and last UTC timestamps: 2025-01-01T00 through 2025-12-31T00.
- Distinct timestamps: 8,737; duplicate timestamps: **0**.
- Missing UTC hourly timestamps within this *requested interval*: **0**.
- Missing or invalid demand values: **0**. Out-of-range observations: **0**.
- Note that **Dec 31 is only represented by the 00:00 hour**. We did not claim all 8,760 hours of calendar year 2025 were downloaded.

## Real-data backtest

- Reproduced using: `PYTHONPATH=src python -m energy_forecast.cli --mode eia-file --input data/pjm_eia_2025_hourly_real.csv --out outputs/real_eia_2025`.
- Forecast design: a 24-hour UTC-day block issued at 00:00 UTC the previous day, 24–47-hour lead time.
- The final one-hour partial UTC day is excluded from evaluation; the 28-day test runs **Dec 3–Dec 30, 2025** (672 hourly observations).
- Validation: 14 complete days ending Dec 2, 2025 (336 hours). Hyperparameters chosen on validation; model fitted on training plus validation before test scoring.
- Training: 7,536 hourly target examples with engineered features, with the first 7 days reserved for lags.

| Forecasting model | Holdout MAE (MW) | Holdout RMSE (MW) |
|:--|--:|--:|
| Same hour last week (seasonal naive) | 10,011.741 | 12,270.214 |
| Same hour two days ago | 8,837.024 | 10,911.901 |
| Histogram gradient boosting | **7,414.287** | **9,304.268** |

Gradient boosting achieved **25.94% lower MAE** than the weekly seasonal baseline, and **16.10% lower MAE** than the two-day baseline on the 28-day real-data holdout.

**Caveats:** The historical backtest assumes EIA actual demand is available through the hour immediately before the forecast issuance timestamp. Actual publication latency and subsequent revisions are not reconstructed, so this is a *retrospective model evaluation*, not an operationally deployable day-ahead forecast. Only one market (PJM), one year, and one 28-day test window were evaluated. No fuel-price, generation-fleet, transmission, or nodal LMP model was constructed. Demand is not a wholesale-price forecast.

## Quality gates and runtime

- `PYTHONPATH=src pytest -q`: 25 passed, 1 skipped (PostgreSQL server required), 0 failed.
- Local SQLite persistence and Plotly dashboard HTML generated as outputs under `outputs/real_eia_2025/`.
- PostgreSQL service, Airflow scheduler, and hosted GitHub Actions CI were not verified by this run.
