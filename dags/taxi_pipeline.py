"""DAG Apache Airflow: щоденний конвеєр NYC Green Taxi.

extract_bronze -> transform_silver -> data_quality -> build_features
    -> [retrain_models щопонеділка] -> inference -> publish_gold
"""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import dag, task

PROJECT = os.environ.get("TAXI_PROJECT_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.environ.get("TAXI_PYTHON", "python3")


def stage(name):
    return BashOperator(task_id=name, bash_command=f"cd {PROJECT} && {PY} -m pipeline.stages {name}",
                        retries=1, retry_delay=timedelta(minutes=5))


@dag(dag_id="nyc_green_taxi_pipeline", schedule="@daily", start_date=datetime(2019, 1, 1),
     catchup=False, tags=["coursework", "taxi"],
     default_args={"owner": "dmytro.isai"})
def taxi_pipeline():
    extract, transform, dq, features = (stage(n) for n in
                                        ("extract_bronze", "transform_silver", "data_quality", "build_features"))
    retrain = stage("retrain_models")
    skip = EmptyOperator(task_id="skip_retrain")
    infer = stage("inference")
    infer.trigger_rule = "none_failed_min_one_success"
    publish = EmptyOperator(task_id="publish_gold")

    @task.branch
    def weekly_retrain(**context):
        # перенавчання раз на тиждень, у понеділок
        return "retrain_models" if context["logical_date"].weekday() == 0 else "skip_retrain"

    extract >> transform >> dq >> features >> weekly_retrain() >> [retrain, skip] >> infer >> publish


taxi_pipeline()
