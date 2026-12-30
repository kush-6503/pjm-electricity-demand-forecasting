"""Dash dashboard on locally generated output; pip install '.[dashboard]' first."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
from dash import Dash, html, dcc, dash_table

base=Path(__file__).resolve().parent / "outputs"
metrics=json.loads((base/"reports"/"metrics.json").read_text())
pred=pd.read_csv(base/"data"/"predictions.csv")
fig=px.line(pred.tail(24*14), x="timestamp_utc", y=["demand_mw","seasonal_naive_mw","ml_forecast_mw"],
            title="PJM Demand: Historical holdout (synthetic demo if labeled)",labels={"value":"Demand (MW)","timestamp_utc":"UTC"})
app=Dash(__name__)
app.layout=html.Div(style={"fontFamily":"Arial","maxWidth":"1150px","margin":"auto","padding":"28px"},children=[
    html.H1("PJM Electricity Demand Forecasting"),
    html.P("SYNTHETIC DATA — NOT ACTUAL EIA OBSERVATIONS" if metrics["synthetic"] else "EIA-930 public historical demand"),
    html.H3("Data quality"),html.Pre(json.dumps(metrics["quality"],indent=2)),
    html.H3("UTC day-ahead historical benchmark"),
    dash_table.DataTable(data=[{"model":k,**v} for k,v in metrics["backtest"]["models"].items()],
                         columns=[{"name":c,"id":c} for c in ["model","MAE_MW","RMSE_MW"]],
                         style_cell={"padding":"10px","textAlign":"left"}),
    dcc.Graph(figure=fig),html.P("UTC-day blocks issued 00:00 UTC on preceding day. Publication latency not modeled. See docs/day_ahead_design.md.")])
if __name__=="__main__": app.run(debug=False, host="0.0.0.0", port=8050)
