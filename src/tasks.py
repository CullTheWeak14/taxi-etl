"""Transform, шар Gold: аналітичні запити до очищених поїздок."""
import pyspark.sql.functions as F
from pyspark.sql import Window


def enrich(trips, zones, payments, vendors):
    """Додає назви зон посадки/висадки, способу оплати і перевізника."""
    pu = zones.select(F.col("LocationID").alias("PULocationID"),
                      F.col("Borough").alias("pu_borough"), F.col("Zone").alias("pu_zone"))
    do = zones.select(F.col("LocationID").alias("DOLocationID"),
                      F.col("Borough").alias("do_borough"), F.col("Zone").alias("do_zone"))
    pay = payments.select(F.col("payment_type").cast("int").alias("payment_type"), "payment_name")
    ven = vendors.select(F.col("VendorID").cast("int").alias("VendorID"),
                         *[c for c in vendors.columns if c != "VendorID"])
    return (trips.join(F.broadcast(pu), "PULocationID", "left")
                 .join(F.broadcast(do), "DOLocationID", "left")
                 .join(F.broadcast(pay), "payment_type", "left")
                 .join(F.broadcast(ven), "VendorID", "left"))


def task1_borough(df, borough):
    """1. Поїздки з посадкою в заданому районі: кількість, середня відстань і вартість."""
    return (df.where(F.lower("pu_borough") == borough.lower())
              .groupBy("pu_borough", "do_borough")
              .agg(F.count("*").alias("trips"),
                   F.round(F.avg("trip_distance"), 2).alias("avg_miles"),
                   F.round(F.avg("total_amount"), 2).alias("avg_total"))
              .orderBy(F.desc("trips")))


def task2_night(df, start_hour, end_hour):
    """2. Нічні поїздки в інтервалі годин (інтервал може переходити через північ)."""
    h = F.col("pickup_hour")
    cond = (h >= start_hour) | (h < end_hour) if start_hour > end_hour else h.between(start_hour, end_hour - 1)
    return (df.where(cond).groupBy("pickup_hour")
              .agg(F.count("*").alias("trips"),
                   F.round(F.avg("total_amount"), 2).alias("avg_total"))
              .orderBy("pickup_hour"))


def task3_long(df, min_miles, n=20):
    """3. Найдовші поїздки, довші за min_miles, з назвами зон."""
    return (df.where(F.col("trip_distance") > min_miles)
              .select("pickup", "pu_zone", "do_zone", "trip_distance",
                      F.round("duration_min", 1).alias("duration_min"), "total_amount")
              .orderBy(F.desc("trip_distance")).limit(n))


def task4_tips(df):
    """4. Чайові за способом оплати."""
    return (df.groupBy("payment_name")
              .agg(F.count("*").alias("trips"),
                   F.round(F.avg("tip_amount"), 2).alias("avg_tip"),
                   F.round(F.avg("tip_pct"), 2).alias("avg_tip_pct"),
                   F.round(F.sum("tip_amount"), 0).alias("total_tips"))
              .orderBy(F.desc("trips")))


def task5_top_zones(df, n):
    """5. Топ-N зон посадки за кількістю поїздок."""
    return (df.groupBy("pu_borough", "pu_zone")
              .agg(F.count("*").alias("trips"),
                   F.round(F.avg("total_amount"), 2).alias("avg_total"))
              .orderBy(F.desc("trips")).limit(n))


def task6_popular_dropoff(df, min_trips=500):
    """6. Вікно: найпопулярніша зона висадки для кожної зони посадки."""
    pairs = df.groupBy("pu_zone", "do_zone").agg(F.count("*").alias("trips"))
    w = Window.partitionBy("pu_zone").orderBy(F.desc("trips"))
    total = Window.partitionBy("pu_zone")
    return (pairs.withColumn("rank", F.row_number().over(w))
                 .withColumn("share_pct", F.round(F.col("trips") / F.sum("trips").over(total) * 100, 1))
                 .withColumn("zone_trips", F.sum("trips").over(total))
                 .where((F.col("rank") == 1) & (F.col("zone_trips") >= min_trips))
                 .drop("rank").orderBy(F.desc("zone_trips")))


def task7_hourly_top3(df):
    """7. Вікно: три найзавантаженіші зони посадки для кожної години доби."""
    hz = df.groupBy("pickup_hour", "pu_zone").agg(F.count("*").alias("trips"))
    w = Window.partitionBy("pickup_hour").orderBy(F.desc("trips"))
    return (hz.withColumn("rank", F.dense_rank().over(w))
              .where(F.col("rank") <= 3).orderBy("pickup_hour", "rank"))


def task8_daily_anomalies(df, window_days=7, z_limit=2.0):
    """8. Денна кількість поїздок, ковзне середнє за 7 днів і z-оцінка для пошуку аномалій."""
    daily = df.groupBy("pickup_date").agg(F.count("*").alias("trips"),
                                          F.round(F.sum("total_amount"), 0).alias("revenue"))
    w = Window.orderBy("pickup_date").rowsBetween(-window_days, -1)
    return (daily
            .withColumn("rolling_mean", F.round(F.avg("trips").over(w), 1))
            .withColumn("rolling_std", F.round(F.stddev("trips").over(w), 1))
            .withColumn("z_score", F.round((F.col("trips") - F.col("rolling_mean")) / F.col("rolling_std"), 2))
            .withColumn("is_anomaly", F.abs(F.col("z_score")) > z_limit)
            .orderBy("pickup_date"))
