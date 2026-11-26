"""Transform, шар Silver: очищення і збагачення поїздок."""
import pyspark.sql.functions as F

NUM_COLS = ["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
            "improvement_surcharge", "total_amount", "congestion_surcharge"]


def clean_zones(zones):
    """Довідник зон: регістр і пробіли в Borough, переплутані широта і довгота."""
    lat, lon = F.col("latitude").cast("double"), F.col("longitude").cast("double")
    swapped = lat < 0  # для Нью-Йорка широта ~40.7, довгота ~-74
    return (zones
            .withColumn("LocationID", F.col("LocationID").cast("int"))
            .withColumn("Borough", F.when(F.upper(F.trim("Borough")) == "EWR", "EWR")
                                    .otherwise(F.initcap(F.trim("Borough"))))
            .withColumn("Zone", F.coalesce(F.col("Zone"), F.lit("Unknown")))
            .withColumn("latitude", F.when(swapped, lon).otherwise(lat))
            .withColumn("longitude", F.when(swapped, lat).otherwise(lon))
            .withColumn("area_km2", F.col("area_km2").cast("double")))


def parse_datetime(col):
    """Дати у двох форматах: ISO і DD/MM/YYYY HH:MM."""
    return F.coalesce(F.to_timestamp(col, "yyyy-MM-dd HH:mm:ss"),
                      F.to_timestamp(col, "dd/MM/yyyy HH:mm"))


def clean_trips(trips, zones, log):
    """Повертає очищену таблицю поїздок; кількість рядків після кожного кроку пише в log."""
    def step(name, df):
        log.append((name, df.count()))
        return df

    df = step("Сирі поїздки (Bronze)", trips)
    df = step("Без повних дублікатів", df.dropDuplicates())

    flag = F.upper(F.trim("store_and_fwd_flag"))
    distance = F.regexp_replace(F.regexp_replace(F.lower("trip_distance"), "mi", ""), ",", ".")
    df = (df
          .withColumn("pickup", parse_datetime("lpep_pickup_datetime"))
          .withColumn("dropoff", parse_datetime("lpep_dropoff_datetime"))
          .withColumn("store_and_fwd_flag",
                      F.when(flag.isin("Y", "YES"), "Y").when(flag.isin("N", "NO"), "N"))
          .withColumn("trip_distance", F.trim(distance).cast("double"))
          .withColumn("trip_distance",
                      F.when(F.col("trip_distance") == 9999, None).otherwise(F.col("trip_distance")))
          .withColumn("PULocationID", F.col("PULocationID").cast("double").cast("int"))
          .withColumn("DOLocationID", F.col("DOLocationID").cast("double").cast("int"))
          .withColumn("passenger_count", F.col("passenger_count").cast("int"))
          .withColumn("passenger_count",
                      F.when(F.col("passenger_count").between(0, 9), F.col("passenger_count")))
          .withColumn("tip_amount_missing", F.col("tip_amount").isNull())
          .withColumn("tip_amount", F.coalesce(F.col("tip_amount"), F.lit("0"))))
    for c in NUM_COLS + ["VendorID", "RatecodeID", "payment_type", "trip_type"]:
        df = df.withColumn(c, F.col(c).cast("double" if c in NUM_COLS else "int"))
    df = df.drop("lpep_pickup_datetime", "lpep_dropoff_datetime", "ehail_fee")

    df = step("Дата розпізнана, січень 2019",
              df.where((F.col("pickup") >= "2019-01-01") & (F.col("pickup") < "2019-02-01")))
    valid_zones = zones.select(F.col("LocationID").alias("zone_id"))
    df = df.join(valid_zones, df.PULocationID == valid_zones.zone_id, "left_semi")
    df = step("Існуюча зона посадки", df)
    df = df.join(valid_zones, df.DOLocationID == valid_zones.zone_id, "left_semi")
    df = step("Існуюча зона висадки", df)

    df = (df
          .withColumn("duration_min",
                      (F.unix_timestamp("dropoff") - F.unix_timestamp("pickup")) / 60)
          .withColumn("speed_mph", F.col("trip_distance") / (F.col("duration_min") / 60)))
    df = step("Коректні тривалість, відстань і вартість",
              df.where(F.col("duration_min").between(1, 300)
                       & F.col("trip_distance").between(0.01, 100)
                       & (F.col("fare_amount") >= 0) & (F.col("total_amount") >= 0)
                       & (F.col("speed_mph") <= 80)))

    return (df
            .withColumn("pickup_date", F.to_date("pickup"))
            .withColumn("pickup_hour", F.hour("pickup"))
            .withColumn("weekday", F.date_format("pickup", "E"))
            .withColumn("tip_pct",
                        F.when(F.col("fare_amount") > 0,
                               F.round(F.col("tip_amount") / F.col("fare_amount") * 100, 2))))
