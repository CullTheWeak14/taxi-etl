"""Етапи пакетного конвеєра для оркестрації в Airflow.

Кожен етап можна запустити окремо: python -m pipeline.stages <назва_етапу>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

DATA = os.environ.get("TAXI_DATA_DIR", "midz_data/dirty")
LAKE = os.environ.get("TAXI_LAKE_DIR", "lakehouse")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
HOLIDAYS = pd.to_datetime(["2019-01-01", "2019-01-21"])
DEM_X = ["PULocationID", "hour", "dow", "is_holiday", "lag_1", "lag_2", "lag_24", "lag_168", "roll_24"]
FILES = {"trips": "green_tripdata_2019-01.csv.gz", "zones": "zones.csv", "payments": "payment_types.csv"}


def path(layer, name):
    os.makedirs(os.path.join(LAKE, layer), exist_ok=True)
    return os.path.join(LAKE, layer, f"{name}.parquet")


def extract_bronze():
    """Сирі файли без змін (усі колонки як текст) -> Bronze."""
    for name, f in FILES.items():
        df = pd.read_csv(os.path.join(DATA, f), dtype=str, keep_default_na=False, na_values=[""])
        df.to_parquet(path("bronze", name), index=False)
        print(f"bronze/{name}: {len(df)} рядків")


def _parse_dt(s):
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce").fillna(
        pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce"))


def transform_silver():
    """Очищення і збагачення -> Silver (ті самі правила, що в ETL на PySpark)."""
    t = pd.read_parquet(path("bronze", "trips")).drop_duplicates()
    z = pd.read_parquet(path("bronze", "zones"))
    pay = pd.read_parquet(path("bronze", "payments"))
    z["LocationID"] = z.LocationID.astype(int)
    for c in ("latitude", "longitude", "area_km2"):
        z[c] = pd.to_numeric(z[c], errors="coerce")
    sw = z.latitude < 0
    z.loc[sw, ["latitude", "longitude"]] = z.loc[sw, ["longitude", "latitude"]].values
    z["Borough"] = z.Borough.str.strip().str.title().replace({"Ewr": "EWR"})

    t["pickup"], t["dropoff"] = _parse_dt(t.lpep_pickup_datetime), _parse_dt(t.lpep_dropoff_datetime)
    t["trip_distance"] = pd.to_numeric(t.trip_distance.str.replace("mi", "").str.replace(",", ".").str.strip(),
                                       errors="coerce")
    for c in ("PULocationID", "DOLocationID", "passenger_count", "payment_type", "VendorID"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    for c in ("fare_amount", "tip_amount", "total_amount", "congestion_surcharge"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["store_and_fwd_flag"] = t.store_and_fwd_flag.str.strip().str.upper().str[0]
    t.loc[~t.passenger_count.between(0, 9), "passenger_count"] = np.nan
    t["tip_amount"] = t.tip_amount.fillna(0)
    t["congestion_surcharge"] = t.congestion_surcharge.fillna(0)
    t["duration_min"] = (t.dropoff - t.pickup).dt.total_seconds() / 60
    ok = (t.pickup.between("2019-01-01", "2019-01-31 23:59:59") & t.PULocationID.isin(z.LocationID)
          & t.DOLocationID.isin(z.LocationID) & t.duration_min.between(1, 300)
          & t.trip_distance.between(0.01, 100) & (t.fare_amount >= 0)
          & (t.trip_distance / (t.duration_min / 60) <= 80))
    t = t[ok].drop(columns=["ehail_fee", "lpep_pickup_datetime", "lpep_dropoff_datetime"])
    t["PULocationID"], t["DOLocationID"] = t.PULocationID.astype(int), t.DOLocationID.astype(int)
    pay["payment_type"] = pay.payment_type.astype(int)
    t = t.merge(pay, on="payment_type", how="left")
    t.to_parquet(path("silver", "trips"), index=False)
    z.to_parquet(path("silver", "zones"), index=False)
    print(f"silver/trips: {len(t)} рядків")


def data_quality():
    """Перевірки якості Silver; при порушенні етап падає і зупиняє конвеєр."""
    t, z = pd.read_parquet(path("silver", "trips")), pd.read_parquet(path("silver", "zones"))
    checks = {
        "унікальність": ~t.duplicated(),
        "повнота зони посадки": t.PULocationID.notna(),
        "дата в січні 2019": t.pickup.between("2019-01-01", "2019-01-31 23:59:59"),
        "відстань 0,01-100 миль": t.trip_distance.between(0.01, 100),
        "пасажирів 0-9 або невідомо": t.passenger_count.between(0, 9) | t.passenger_count.isna(),
        "зона посадки в довіднику": t.PULocationID.isin(z.LocationID),
        "зона висадки в довіднику": t.DOLocationID.isin(z.LocationID),
        "прапорець Y/N": t.store_and_fwd_flag.isin(["Y", "N"]),
        "тариф невід'ємний": t.fare_amount >= 0,
        "тривалість 1-300 хв": t.duration_min.between(1, 300),
    }
    rep = {k: round(float(v.mean() * 100), 3) for k, v in checks.items()}
    with open(path("gold", "dq_report").replace(".parquet", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    failed = [k for k, v in rep.items() if v < 100]
    print(rep)
    if failed:
        raise ValueError(f"Перевірки якості не пройдено: {failed}")


def build_features():
    """Агрегація зона x година і лагові ознаки -> Gold (Feature Store)."""
    t = pd.read_parquet(path("silver", "trips"))
    busy = t.PULocationID.value_counts()
    zones_m = busy[busy >= 1000].index
    hours = pd.date_range(t.pickup.min().floor("D"), t.pickup.max().floor("h"), freq="h")
    cnt = t[t.PULocationID.isin(zones_m)].assign(ts=t.pickup.dt.floor("h")).groupby(["PULocationID", "ts"]).size()
    grid = pd.MultiIndex.from_product([zones_m, hours], names=["PULocationID", "ts"])
    dem = cnt.reindex(grid, fill_value=0).rename("trips").reset_index().sort_values(["PULocationID", "ts"])
    g = dem.groupby("PULocationID").trips
    for lag in (1, 2, 24, 168):
        dem[f"lag_{lag}"] = g.shift(lag)
    dem["roll_24"] = g.transform(lambda s: s.shift(1).rolling(24).mean())
    dem["hour"], dem["dow"] = dem.ts.dt.hour, dem.ts.dt.dayofweek
    dem["is_holiday"] = (dem.ts.dt.normalize().isin(HOLIDAYS) | (dem.dow >= 5)).astype(int)
    dem = dem.dropna().reset_index(drop=True)
    dem.to_parquet(path("gold", "features_zone_hour"), index=False)
    print(f"gold/features_zone_hour: {len(dem)} рядків, {len(zones_m)} зон")


def retrain_models():
    """Перенавчання моделі попиту і реєстрація нової версії в MLflow."""
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error

    dem = pd.read_parquet(path("gold", "features_zone_hour"))
    split = dem.ts.max() - pd.Timedelta(days=7)
    tr, te = dem[dem.ts <= split], dem[dem.ts > split]
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          categorical_features=[0], loss="poisson", random_state=42)
    model.fit(tr[DEM_X], tr.trips)
    mae = mean_absolute_error(te.trips, model.predict(te[DEM_X]))
    model.fit(dem[DEM_X], dem.trips)                      # фінальна модель на всіх даних
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("nyc-green-taxi")
    with mlflow.start_run(run_name="demand_hgb_airflow"):
        mlflow.log_params({"max_iter": 400, "rows": len(dem), "source": "airflow"})
        mlflow.log_metric("MAE_last_week", mae)
        mlflow.sklearn.log_model(model, name="model", registered_model_name="taxi_demand",
                                 serialization_format="cloudpickle", input_example=dem[DEM_X].head(3))
    print(f"Модель перенавчено, MAE за останній тиждень {mae:.3f}")


def inference():
    """Прогноз для останньої години, перевірка аномалії по місту -> Gold."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_URI)
    model = mlflow.sklearn.load_model("models:/taxi_demand/latest")
    dem = pd.read_parquet(path("gold", "features_zone_hour"))
    recent = dem[dem.ts > dem.ts.max() - pd.Timedelta(hours=73)].copy()
    recent["pred"] = model.predict(recent[DEM_X])
    city = recent.groupby("ts")[["trips", "pred"]].sum()
    resid = city.trips - city.pred
    z = resid.iloc[-1] / resid.iloc[:-1].std()
    last = recent[recent.ts == recent.ts.max()]
    last = last.assign(city_z=round(float(z), 2), city_alert=bool(abs(z) > 3))
    last.to_parquet(path("gold", "predictions_latest"), index=False)
    top = last.nlargest(5, "pred")[["PULocationID", "pred"]].round(1).to_dict("records")
    print(f"Година {last.ts.iloc[0]}: z = {z:.2f}, тривога = {abs(z) > 3}; топ зон: {top}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
