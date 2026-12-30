> **Updated 2026-11-17:** The default forecast is now the issue-time-safe UTC-day block design documented in [day_ahead_design.md](day_ahead_design.md). This document describes the original legacy-lag24 methodology only; its results must not be presented as operational day-ahead forecasting.

# Modeling methodology and limitations

**Market:** PJM Interconnection, selected for its importance in U.S. wholesale power systems. PJM is a grid operator; this is not a nodal locational-marginal-price model. Demand is measured in MW, not MWh, and is not electricity price.

**Data:** The production ingestion path calls EIA API v2 `electricity/rto/region-data/data` with `frequency=hourly`, `respondent=PJM`, `type=D`, `data[0]=value`, an explicit historical date window, and complete pagination. `D` means actual hourly demand; EIA's reported day-ahead demand forecast (`DF`) is NOT used as an input to avoid ambiguity. API retrieval requires a free EIA key. EIA data revisions and latency can change retrospective results.

**Demo mode:** Demo observations and their metrics are deterministically **SYNTHETIC**. They are not EIA data and cannot establish real model skill. Run `energy-forecast --mode eia ...` after obtaining an API key for evidence from historical observations.

**Time:** Hourly values keyed by UTC timestamps, eliminating duplicate local clock-hour ambiguity during daylight saving changes. Calendar features use `America/New_York` (hour, day of week, month). Daily aggregations use UTC days; 24 actual values are required to label a day complete.

**Quality:** Parse timestamps with explicit UTC assumption. Reject conflicting duplicate measurements. Exact duplicates collapse to one. Out-of-range values become missing and are counted (1,000–300,000 MW thresholds are *illustrative sanity checks*, not official PJM operating limits). Missing hours are inserted as NaN, not interpolated. Scores exclude records missing a current target or required historical lag. Reports disclose the proportion removed.

**Forecast and information horizon:** This is a retrospective *fixed-history day-ahead-style* benchmark, not a deployed forecast. For target hour `t`, observed demand predictors reference `t−24`, `t−48`, `t−168`, and rolling windows ending by `t−24`. No true future demand, price, or real-time weather enters the model. An actual operational day-ahead release time could require longer lags for some target hours; production scheduling would need an explicit issue-time/availability contract. No historical weather data is bundled, avoiding falsely attributing weather effects.

**Data split:** Chronological training period, following 14-day validation, and final 28-day untouched test. A small hyperparameter grid selects a gradient-boosting model on validation MAE; retrain on training + validation then evaluate test once. Seasonal naive baseline uses `t−168`; previous-day uses `t−24`. MAE and RMSE are measured in MW; sMAPE is auxiliary. Test examples with missing lags are dropped, which may bias scores; examine `quality` report and modify the strategy for production.

**Model limitations:** Historical comparison does not guarantee performance in extreme weather, outages, holidays, changes in grid boundaries, major load additions, or demand response. Without actual market prices, this dataset does not predict LMP, dispatch, congestion, or generator economics. Forecasting does not involve a physical power-flow simulation.

**Reproducibility:** Demo seed 21, deterministic split and model seed 42. SQL refresh uses a single transaction. GitHub Actions includes unit tests, demo artifact generation, and PostgreSQL service check. Airflow DAG is illustrative and schedules a fixed historical backtest; for continuously updating models, change the dates based on data availability and enforce data publication lag before release.
