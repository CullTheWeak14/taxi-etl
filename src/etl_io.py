"""Extract і Load: SparkSession, читання CSV і запис шарів Lakehouse у Parquet."""
import os

import pyspark.sql.functions as F
from pyspark.sql import SparkSession

DATA_DIR = os.environ.get("TAXI_DATA_DIR", "midz_data/dirty")
LAKE_DIR = os.environ.get("TAXI_LAKE_DIR", "lakehouse")


def create_session(app_name="taxi-etl"):
    return (SparkSession.builder
            .master("local[*]")
            .appName(app_name)
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.session.timeZone", "UTC")
            # некоректні значення при розборі дат і типів стають NULL, а не помилкою
            .config("spark.sql.ansi.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def read_csv(spark, file_name):
    """Bronze: усі колонки читаються як рядки, без жодних перетворень.

    Типи задаються лише на шарі Silver, бо в сирих даних є дати у двох форматах,
    відстань з комою та одиницями і дробові коди зон.
    """
    return spark.read.csv(os.path.join(DATA_DIR, file_name), header=True,
                          inferSchema=False, quote='"', escape='"')


def write_layer(df, layer, name, partition_by=None, csv=False):
    """Записує таблицю у lakehouse/<layer>/<name> у форматі Parquet (і CSV за потреби)."""
    path = os.path.join(LAKE_DIR, layer, name)
    writer = df.write.mode("overwrite")
    if partition_by:
        writer = writer.partitionBy(partition_by)
    writer.parquet(path)
    if csv:
        df.coalesce(1).write.mode("overwrite").csv(path + "_csv", header=True)
    print(f"Збережено {layer}/{name}")
    return path


def null_report(df):
    """Кількість пропусків у кожній колонці."""
    return df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns])
