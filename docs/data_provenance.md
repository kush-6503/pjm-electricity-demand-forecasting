# Real-data retrieval and provenance

EIA-930 is the authoritative source for aggregate balancing-authority hourly actual demand. The EIA v2 endpoint is `https://api.eia.gov/v2/electricity/rto/region-data/data/`, with facets `respondent=PJM` and `type=D`, `frequency=hourly`, and UTC hourly period stamps. The client paginates and validates the returned number of rows; it will **not** fall back to synthetic data if the request fails.

Run:

```bash
# Obtain a free EIA key at https://www.eia.gov/opendata/
export EIA_API_KEY='YOUR_KEY'    # PowerShell: $env:EIA_API_KEY='YOUR_KEY'
energy-forecast --mode eia --start 2025-01-01T00 --end 2025-12-31T23 --out outputs-eia
```

Capture the retrieval date/time, date range, request URL with key redacted, source units, number of returned rows, gap/duplicate counts, any revisions and the model metrics report. EIA actual demand can be revised. The EIA-930 grid monitor also offers downloadable six-month BA/regional CSV files if API access is unavailable; manual export requires explicit column and timezone mapping before use.

`data/pjm_eia_2025_hourly_real.csv` holds the observed EIA-930 PJM demand used for the reported backtest (8,737 hourly rows). Offline demo output is labelled `SYNTHETIC_DEMO_NOT_EIA` and is not evidence of model skill. The reported metrics require scikit-learn below 1.9; version 1.9 gives a gradient boosting MAE of 7,478 MW.
