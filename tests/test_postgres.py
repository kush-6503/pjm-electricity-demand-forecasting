"""Run with a real DATABASE_URL=postgresql+psycopg://...; skip otherwise."""
import os
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from energy_forecast.store import persist_hourly
from energy_forecast.demo import make_synthetic
from energy_forecast.quality import clean_hourly

URL = os.getenv('POSTGRES_TEST_URL', '')
pytestmark = pytest.mark.skipif(not URL.startswith('postgresql'), reason='POSTGRES_TEST_URL required')

def test_pg_round_trip_and_atomic_replace():
    data, _ = clean_hourly(make_synthetic(100).iloc[:96])
    count = persist_hourly(data, URL)
    engine = create_engine(URL)
    with engine.connect() as con:
        assert con.execute(text('select count(*) from demand_hourly')).scalar_one() == count
        assert con.execute(text('select count(*) from demand_hourly where market=:m'), {'m':'PJM'}).scalar_one() == count
    again = persist_hourly(data.iloc[:48], URL)
    with engine.connect() as con:
        assert con.execute(text('select count(*) from demand_hourly')).scalar_one() == again == 48
    engine.dispose()
