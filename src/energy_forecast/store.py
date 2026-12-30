"""Relational storage (SQLite default, PostgreSQL via DATABASE_URL)."""
from sqlalchemy import create_engine, text
from pathlib import Path
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS demand_hourly (
    timestamp_utc TEXT PRIMARY KEY,
    market TEXT NOT NULL,
    demand_mw REAL,
    is_missing_or_invalid INTEGER NOT NULL,
    source TEXT NOT NULL
)
"""


def persist_hourly(data: pd.DataFrame, url: str) -> int:
    """Atomic refresh of one run, portable across SQLite/Postgres."""
    engine = create_engine(url)
    frame = data.copy()
    frame["timestamp_utc"] = pd.to_datetime(frame.timestamp_utc, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    frame["market"] = "PJM"
    frame["source"] = frame.get("source", "EIA-930 or SYNTHETIC")
    frame["is_missing_or_invalid"] = frame["is_missing_or_invalid"].astype(int)
    frame = frame[["timestamp_utc", "market", "demand_mw", "is_missing_or_invalid", "source"]]
    with engine.begin() as con:
        con.execute(text(SCHEMA))
        con.execute(text("DELETE FROM demand_hourly"))
        records = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
        con.execute(text("INSERT INTO demand_hourly (timestamp_utc, market, demand_mw, is_missing_or_invalid, source) VALUES (:timestamp_utc, :market, :demand_mw, :is_missing_or_invalid, :source)"), records)
    engine.dispose()
    return len(frame)
