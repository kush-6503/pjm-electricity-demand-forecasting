"""Single entry point for reproducible ingestion, checks, features, SQL and evaluation."""
from pathlib import Path
import json
import os
import pandas as pd
import plotly.graph_objects as go
from .quality import clean_hourly, daily_aggregation
from .model import fit_backtest
from .day_ahead import backtest_day_ahead, make_day_ahead_features
from .store import persist_hourly
from .demo import make_synthetic
from .eia import fetch_eia


def run_pipeline(mode="demo", out_dir="outputs", start="2025-01-01T00", end="2025-12-31T23", database_url=None, forecast_design="block-day-ahead", input_file=None):
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "dashboard").mkdir(parents=True, exist_ok=True)
    if mode == "demo":
        raw = make_synthetic()
    elif mode == "eia":
        raw = fetch_eia(start=start, end=end)
    elif mode == "eia-file":
        if not input_file:
            raise ValueError("--input is required when using --mode eia-file")
        raw = pd.read_csv(input_file)
        if not {"timestamp_utc", "demand_mw"}.issubset(raw.columns):
            raise ValueError("Local EIA CSV must have timestamp_utc and demand_mw columns")
    else:
        raise ValueError("mode must be demo, eia or eia-file")
    raw.to_csv(out / "data" / "raw_hourly.csv", index=False)
    clean, quality = clean_hourly(raw)
    clean["source"] = "SYNTHETIC_DEMO_NOT_EIA" if mode == "demo" else "EIA-930"
    clean.to_csv(out / "data" / "clean_hourly.csv", index=False)
    daily = daily_aggregation(clean)
    daily.to_csv(out / "data" / "daily.csv", index=False)
    if forecast_design == "block-day-ahead":
        features = make_day_ahead_features(clean)
    elif forecast_design == "legacy-lag24":
        from .features import build_features
        features = build_features(clean)
    else:
        raise ValueError("Unknown forecast_design")
    features.to_csv(out / "data" / "model_ready_features.csv", index=False)
    url = database_url or os.getenv("DATABASE_URL") or f"sqlite:///{(out / 'demand.sqlite').resolve()}"
    rows_saved = persist_hourly(clean, url)
    predictions, scores = (backtest_day_ahead(clean) if forecast_design == "block-day-ahead"
                           else fit_backtest(clean))
    predictions.to_csv(out / "data" / "predictions.csv", index=False)
    report = {"mode": mode, "synthetic": mode == "demo", "market": "PJM", "data_source":
              "SYNTHETIC_DEMO_NOT_EIA" if mode == "demo" else "EIA-930 public API" if mode == "eia" else "EIA-930 PJM user-exported CSV",
              "quality": quality, "rows_saved_to_sql": rows_saved,
              "forecast_design": forecast_design, "backtest": scores}
    (out / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    fig = go.Figure()
    tail = predictions.tail(24 * 7)
    for col, label in [("demand_mw", "Actual"), ("seasonal_naive_mw", "Same hour last week"), ("ml_forecast_mw", "Gradient boosting")]:
        fig.add_trace(go.Scatter(x=tail.timestamp_utc, y=tail[col], mode="lines", name=label))
    fig.update_layout(title=f"PJM hourly load: {'SYNTHETIC DEMONSTRATION' if mode == 'demo' else 'EIA-930 historical holdout'}",
                      xaxis_title="UTC", yaxis_title="MW", template="plotly_white")
    fig.write_html(str(out / "dashboard" / "forecast.html"), include_plotlyjs=True)
    return report
