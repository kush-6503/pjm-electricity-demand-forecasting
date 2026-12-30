# US Electricity Demand Forecasting & Model-Ready Data Pipeline

**PJM / EIA-930 · Python · Pandas · Scikit-learn · SQLAlchemy · PostgreSQL · Airflow · Plotly Dash**

Portfolio pipeline that validates hourly load observations, persists data in SQL, engineers *issue-time safe* day-ahead features, compares seasonal baselines against histogram gradient boosting and exports CSV/JSON/interactive charts. Includes PostgreSQL and Airflow integration verification jobs in GitHub Actions.

## Real-data result (PJM, EIA-930, 2025)

28-day chronological holdout (672 hours), 24-47 hour lead time:

| Model | MAE (MW) | RMSE (MW) |
|---|---|---|
| Same hour last week | 10,012 | 12,270 |
| Same hour two days ago | 8,837 | 10,912 |
| Histogram gradient boosting | **7,414** | **9,304** |

25.9% lower MAE than the weekly baseline. This is a retrospective backtest on one market and one window, not an operational forecast. Details: `reports/REAL_EIA_2025_VERIFICATION.md`.

```bash
PYTHONPATH=src python -m energy_forecast.cli --mode eia-file --input data/pjm_eia_2025_hourly_real.csv --out outputs/real_eia_2025
```
Data source: U.S. Energy Information Administration.

![Forecast chart](docs/forecast.png)

```mermaid
flowchart LR
  E[EIA-930 CSV or API] --> Q[Quality checks] --> S[(SQLite / PostgreSQL)]
  S --> F[Issue-time-safe features] --> M[Baselines and gradient boosting] --> D[Dash / Plotly]
```

## Fast start (offline synthetic demonstration)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e '.[test,dashboard]'
energy-forecast --mode demo --out outputs
python -m pytest -q tests
python dashboard.py
```

`http://127.0.0.1:8050` serves the dashboard; `outputs/dashboard/forecast.html` is a stand-alone chart. Run from the project root. The included `outputs/` files were actually produced by the synthetic demo.

## Download fresh data with the EIA API

Get your **free API key** at https://www.eia.gov/opendata/ and set it as `EIA_API_KEY` in your shell (never commit API secrets):

```bash
# macOS/Linux
export EIA_API_KEY='YOUR_KEY'
energy-forecast --mode eia --start 2025-01-01T00 --end 2025-12-31T23 --out outputs-eia
# Windows PowerShell:
# $env:EIA_API_KEY='YOUR_KEY'
```

All EIA download failures surface as errors, never as synthetic substitutes. Inspect `outputs-eia/reports/metrics.json`, `outputs-eia/data/clean_hourly.csv` and `outputs-eia/data/predictions.csv`. Report the actual retrieval date, source series, hours available, quality findings and MAE/RMSE. If EIA errors occur, no real performance score should be claimed. See `docs/data_provenance.md`.

## Forecast definition

On UTC date **D-1 at 00:00 UTC**, forecast **all 24 hours of UTC date D** as a batch. The lead times are **24–47 hours**, and all history-derived inputs are known strictly before issue time (subject to historical publication latency assumption). Target calendar metadata can be known in advance. Train/validation/test are strictly chronological, with a final holdout of 28 UTC days and a preceding 14-day validation period. Full details: `docs/day_ahead_design.md`.

For comparison with original project, `--forecast-design legacy-lag24` exposes the older analysis (not a true day-ahead operational design); **the default** is `block-day-ahead`.

## PostgreSQL and Airflow

```bash
docker compose up --build
```

This runs a synthetic demonstration against a PostgreSQL 16 service plus the Dash frontend; it does **not** mean PostgreSQL was verified in the current build environment. The GitHub Actions `postgres-integration` job runs a real round-trip test and pipeline against PostgreSQL on GitHub runners.

`dags/pjm_pipeline_dag.py` schedules a rolling historical benchmark; real mode requires EIA_API_KEY. CI explicitly sets `ENERGY_PIPELINE_MODE=demo` for a deterministic Airflow smoke run. The `airflow-dag` GitHub Actions job imports the DAG and runs it once with that demo data (passed December 2026). See `.github/workflows/ci.yml`.

## Verification status
- Local (December 2026): 27 tests pass, 1 PostgreSQL test is skipped without a server, and the real-data backtest reproduces.
- GitHub Actions (December 2026): the PostgreSQL round-trip test and pipeline pass, and the Airflow DAG runs once on synthetic demo data.
- Not verified: a scheduled production run with a live EIA API key, and Docker Compose.
