"""ETL-конвеєр NYC Green Taxi (січень 2019) на PySpark: Bronze -> Silver -> Gold."""
import sys

sys.path.insert(0, "src")

import pyspark.sql.functions as F

from cleaning import clean_trips, clean_zones
from etl_io import create_session, null_report, read_csv, write_layer
from tasks import (enrich, task1_borough, task2_night, task3_long, task4_tips,
                   task5_top_zones, task6_popular_dropoff, task7_hourly_top3,
                   task8_daily_anomalies)


def ask(prompt, default, cast=str):
    value = input(f"{prompt} [{default}]: ").strip()
    return cast(value) if value else default


def main():
    spark = create_session()
    spark.sparkContext.setLogLevel("ERROR")

    # Extract -> Bronze
    print("=== Extract ===")
    raw = {name: read_csv(spark, file) for name, file in [
        ("trips", "green_tripdata_2019-01.csv.gz"), ("zones", "zones.csv"),
        ("payments", "payment_types.csv"), ("vendors", "vendors.csv"),
        ("rate_codes", "rate_codes.csv"), ("trip_types", "trip_types.csv")]}
    for name, df in raw.items():
        print(f"{name}: {df.count()} рядків, {len(df.columns)} колонок")
        write_layer(df, "bronze", name)
    raw["trips"].printSchema()
    print("Пропуски в сирих поїздках:")
    null_report(raw["trips"]).show(vertical=True)

    # Transform -> Silver
    print("=== Transform (Silver) ===")
    zones = clean_zones(raw["zones"])
    log = []
    trips = clean_trips(raw["trips"], zones, log).cache()
    for step, n in log:
        print(f"{step:45s} {n:>8}")
    silver = enrich(trips, zones, raw["payments"], raw["vendors"]).cache()
    write_layer(zones, "silver", "zones")
    write_layer(silver, "silver", "trips", partition_by="pickup_date")
    silver.select("pickup", "pu_zone", "do_zone", "trip_distance", "duration_min",
                  "total_amount", "payment_name").show(5, truncate=False)

    # Gold: аналітичні задачі
    print("=== Transform (Gold) ===")
    borough = ask("Район посадки", "Manhattan")
    start_h = ask("Початок нічного інтервалу, год", 22, int)
    end_h = ask("Кінець нічного інтервалу, год", 6, int)
    min_miles = ask("Мінімальна відстань довгої поїздки, миль", 30.0, float)
    top_n = ask("Кількість зон у топі", 10, int)

    results = {
        "t1_borough": task1_borough(silver, borough),
        "t2_night": task2_night(silver, start_h, end_h),
        "t3_long_trips": task3_long(silver, min_miles),
        "t4_tips_by_payment": task4_tips(silver),
        "t5_top_zones": task5_top_zones(silver, top_n),
        "t6_popular_dropoff": task6_popular_dropoff(silver),
        "t7_hourly_top3": task7_hourly_top3(silver),
        "t8_daily_anomalies": task8_daily_anomalies(silver),
    }
    for name, df in results.items():
        print(f"--- {name} ---")
        df.show(24 if name in ("t2_night", "t7_hourly_top3") else 10, truncate=False)

    # Load -> Gold
    print("=== Load ===")
    for name, df in results.items():
        write_layer(df, "gold", name, csv=True)
    anomalies = results["t8_daily_anomalies"].where("is_anomaly").count()
    print(f"Очищених поїздок: {trips.count()}, аномальних днів: {anomalies}")
    spark.stop()


if __name__ == "__main__":
    main()
