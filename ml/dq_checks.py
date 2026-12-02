"""Перевірки якості даних (Data Quality) для шарів Bronze і Silver.

Кожна перевірка це «очікування» в стилі Great Expectations: правило, яке має
виконуватись для кожного рядка. Результат - частка рядків, що проходять правило.
"""
import json

import numpy as np
import pandas as pd

D = "midz_data/dirty/"
ISO = "%Y-%m-%d %H:%M:%S"


def parse_any(s):
    return pd.to_datetime(s, format=ISO, errors="coerce").fillna(
        pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce"))


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace("mi", "").str.replace(",", ".").str.strip(), errors="coerce")


def expectations(df, zones, strict_types):
    """Повертає {назва перевірки: булева маска рядків, що її проходять}."""
    pick = pd.to_datetime(df.lpep_pickup_datetime, format=ISO, errors="coerce") if strict_types \
        else df.pickup
    drop = pd.to_datetime(df.lpep_dropoff_datetime, format=ISO, errors="coerce") if strict_types \
        else df.dropoff
    dist = pd.to_numeric(df.trip_distance, errors="coerce") if strict_types else df.trip_distance
    dur = (drop - pick).dt.total_seconds() / 60
    z = set(zones.LocationID)
    return {
        "Унікальність: немає повних дублікатів": ~df.duplicated(),
        "Повнота: зона посадки не порожня": df.PULocationID.notna(),
        "Повнота: чайові не порожні": df.tip_amount.notna(),
        "Формат: дата посадки у форматі ISO": pick.notna(),
        "Діапазон: дата посадки в січні 2019": pick.between("2019-01-01", "2019-01-31 23:59:59"),
        "Формат: відстань числова": dist.notna(),
        "Діапазон: відстань від 0,01 до 100 миль": dist.between(0.01, 100),
        "Діапазон: пасажирів від 0 до 9 або невідомо": df.passenger_count.between(0, 9) | df.passenger_count.isna(),
        "Цілісність: зона посадки є в довіднику": df.PULocationID.isin(z),
        "Цілісність: зона висадки є в довіднику": df.DOLocationID.isin(z),
        "Домен: прапорець лише Y або N": df.store_and_fwd_flag.isin(["Y", "N"]),
        "Діапазон: тариф невід'ємний": df.fare_amount >= 0,
        "Діапазон: тривалість від 1 до 300 хв": dur.between(1, 300),
    }


def run_suite(df, zones, strict_types):
    res = {k: float(v.mean() * 100) for k, v in expectations(df, zones, strict_types).items()}
    return res


if __name__ == "__main__":
    raw = pd.read_csv(D + "green_tripdata_2019-01.csv.gz", low_memory=False)
    zones = pd.read_csv(D + "zones.csv")

    # Silver: та сама логіка очищення, що в ETL-конвеєрі
    s = raw.drop_duplicates().copy()
    s["pickup"], s["dropoff"] = parse_any(s.lpep_pickup_datetime), parse_any(s.lpep_dropoff_datetime)
    s["trip_distance"] = to_num(s.trip_distance)
    s["store_and_fwd_flag"] = s.store_and_fwd_flag.str.strip().str.upper().str[0]
    s.loc[~s.passenger_count.between(0, 9), "passenger_count"] = np.nan
    s["tip_amount"] = s.tip_amount.fillna(0)
    dur = (s.dropoff - s.pickup).dt.total_seconds() / 60
    s = s[s.pickup.between("2019-01-01", "2019-01-31 23:59:59") & s.PULocationID.isin(zones.LocationID)
          & s.DOLocationID.isin(zones.LocationID) & dur.between(1, 300)
          & s.trip_distance.between(0.01, 100) & (s.fare_amount >= 0)
          & (s.trip_distance / (dur / 60) <= 80)]                 # середня швидкість до 80 миль/год

    bronze, silver = run_suite(raw, zones, True), run_suite(s, zones, False)
    rep = pd.DataFrame({"Bronze, %": bronze, "Silver, %": silver}).round(2)
    rep["Статус Silver"] = np.where(rep["Silver, %"] >= 100, "пройдено", "не пройдено")
    print(f"Рядків: Bronze {len(raw)}, Silver {len(s)}")
    print(rep.to_string())
    print("Частка повністю коректних рядків, Bronze:",
          round(pd.concat(expectations(raw, zones, True), axis=1).all(axis=1).mean() * 100, 2), "%")
    with open("gold/dq_report.json", "w", encoding="utf-8") as f:
        json.dump({"rows_bronze": len(raw), "rows_silver": len(s), "bronze": bronze, "silver": silver},
                  f, ensure_ascii=False, indent=2)
