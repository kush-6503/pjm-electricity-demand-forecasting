"""Retrieve hourly demand from EIA v2; never silently substitute demo data."""
from __future__ import annotations
import os
import time
from pathlib import Path
import pandas as pd
import requests

EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"


def fetch_eia(start: str, end: str, respondent: str = "PJM", api_key: str | None = None,
              page_size: int = 5000, session=None) -> pd.DataFrame:
    """Return actual demand D, UTC hourly; raise on API errors/incomplete pagination."""
    api_key = api_key or os.getenv("EIA_API_KEY")
    if not api_key:
        raise ValueError("EIA_API_KEY required for live EIA downloads; see https://www.eia.gov/opendata/")
    if respondent != "PJM":
        raise ValueError("This portfolio's scope is PJM; do not mix balancing authorities")
    client = session or requests.Session()
    rows, offset, total = [], 0, None
    while True:
        params = {
            "api_key": api_key, "frequency": "hourly", "data[0]": "value",
            "facets[respondent][]": respondent, "facets[type][]": "D",
            "start": start, "end": end, "offset": offset, "length": page_size,
            "sort[0][column]": "period", "sort[0][direction]": "asc",
        }
        last_error = None
        for attempt in range(3):
            try:
                response = client.get(EIA_URL, params=params, timeout=45)
                response.raise_for_status()
                payload = response.json()
                if "error" in payload:
                    raise RuntimeError(f"EIA API error: {payload['error']}")
                result = payload["response"]
                batch = result["data"]
                total = int(result["total"])
                break
            except (requests.RequestException, ValueError, KeyError) as exc:
                last_error = exc
                if attempt == 2:
                    raise RuntimeError(f"EIA retrieval failed (offset={offset}): {exc}") from exc
                time.sleep(0.5 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if offset >= total:
            break
    if total is None or len(rows) != total:
        raise RuntimeError(f"Incomplete EIA retrieval: received {len(rows)} rows, expected {total}")
    if not rows:
        raise ValueError("EIA returned no demand records for requested window")
    raw = pd.DataFrame(rows)
    if "period" not in raw or "value" not in raw:
        raise ValueError("Unexpected EIA response columns")
    # EIA hourly frequency is UTC; the local-hourly variant is deliberately not used.
    periods = pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True, errors="coerce")
    if periods.isna().any():
        raise ValueError("Invalid EIA hourly timestamps")
    data = pd.DataFrame({"timestamp_utc": periods, "demand_mw": pd.to_numeric(raw["value"], errors="coerce"),
                         "source": "EIA-930", "market": respondent, "data_type": "actual"})
    if raw.get("respondent", pd.Series([respondent] * len(raw))).ne(respondent).any():
        raise ValueError("EIA returned a non-PJM series")
    if raw.get("type", pd.Series(["D"] * len(raw))).ne("D").any():
        raise ValueError("EIA returned values other than actual demand")
    return data


def save_raw_eia(data: pd.DataFrame, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path
