"""Airflow 2.10 DAG: rolling historical PJM load benchmark.

Production needs a configured EIA_API_KEY. CI can set ENERGY_PIPELINE_MODE=demo.
This is a scheduled retrospective benchmarking task, not a power dispatch model.
"""
from __future__ import annotations
import os
from datetime import datetime, timedelta, timezone
from airflow import DAG
from airflow.operators.python import PythonOperator


def run():
    from energy_forecast.pipeline import run_pipeline
    mode = os.environ.get('ENERGY_PIPELINE_MODE', 'eia')
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
    start = end - timedelta(days=240)
    return run_pipeline(mode=mode, out_dir=os.environ.get('ENERGY_OUTPUT_DIR', '/opt/airflow/outputs'),
                        start=start.strftime('%Y-%m-%dT%H'), end=end.strftime('%Y-%m-%dT%H'))

with DAG(dag_id='pjm_eia_demand_backtest',
         start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
         schedule='@daily', catchup=False,
         default_args={'retries': 2, 'retry_delay': timedelta(minutes=5)},
         tags=['energy', 'pjm', 'forecast']) as dag:
    pipeline = PythonOperator(task_id='fetch_validate_train_benchmark', python_callable=run)
