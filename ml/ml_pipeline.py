# 1. Підготовка середовища і очищених даних (шар Silver)
import os
import warnings

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.makedirs("figs", exist_ok=True)
os.makedirs("gold", exist_ok=True)
plt.rcParams["figure.figsize"] = (11, 4.5)
D = "midz_data/dirty/"
HOLIDAYS = pd.to_datetime(["2019-01-01", "2019-01-21"])
SPLIT = pd.Timestamp("2019-01-25")          # навчання до 24.01, тест 25-31.01
mlflow.set_tracking_uri("sqlite:///mlflow.db")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figs/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}


def parse_dt(s):
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce") \
        .fillna(pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce"))


t = pd.read_csv(D + "green_tripdata_2019-01.csv.gz", low_memory=False).drop_duplicates()
z = pd.read_csv(D + "zones.csv")
sw = z.latitude < 0
z.loc[sw, ["latitude", "longitude"]] = z.loc[sw, ["longitude", "latitude"]].values
z["Borough"] = z.Borough.str.strip().str.title().replace({"Ewr": "EWR"})
t["pickup"], t["dropoff"] = parse_dt(t.lpep_pickup_datetime), parse_dt(t.lpep_dropoff_datetime)
t["duration"] = (t.dropoff - t.pickup).dt.total_seconds() / 60
t["distance"] = pd.to_numeric(t.trip_distance.astype(str).str.replace("mi", "").str.replace(",", ".").str.strip(),
                              errors="coerce")
t = t[(t.pickup >= "2019-01-01") & (t.pickup < "2019-02-01")
      & t.PULocationID.isin(z.LocationID) & t.DOLocationID.isin(z.LocationID)
      & t.duration.between(1, 180) & t.distance.between(0.1, 60)
      & (t.distance / (t.duration / 60) <= 60) & (t.fare_amount >= 0)].copy()
t["PULocationID"] = t.PULocationID.astype(int)
print("Очищених поїздок:", len(t))

# 2. Формування ознак (Feature Store у шарі Gold)
cent = z.set_index("LocationID")[["latitude", "longitude"]]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))          # милі


pu, do = cent.reindex(t.PULocationID).values, cent.reindex(t.DOLocationID).values
t["centroid_miles"] = np.nan_to_num(haversine(pu[:, 0], pu[:, 1], do[:, 0], do[:, 1]), nan=-1)
t["hour"] = t.pickup.dt.hour
t["dow"] = t.pickup.dt.dayofweek
t["is_holiday"] = (t.pickup.dt.normalize().isin(HOLIDAYS) | (t.dow >= 5)).astype(int)
t["same_zone"] = (t.PULocationID == t.DOLocationID).astype(int)
trip_feat = t[["pickup", "PULocationID", "DOLocationID", "hour", "dow", "is_holiday", "distance",
               "centroid_miles", "same_zone", "duration"]]
trip_feat.to_parquet("gold/features_trips.parquet")

hours = pd.date_range("2019-01-01", "2019-01-31 23:00", freq="h")
busy = t.PULocationID.value_counts()
zones_m = busy[busy >= 1000].index                     # зони з достатнім попитом
cnt = (t[t.PULocationID.isin(zones_m)].assign(ts=t.pickup.dt.floor("h"))
       .groupby(["PULocationID", "ts"]).size())
grid = pd.MultiIndex.from_product([zones_m, hours], names=["PULocationID", "ts"])
dem = cnt.reindex(grid, fill_value=0).rename("trips").reset_index().sort_values(["PULocationID", "ts"])
g = dem.groupby("PULocationID").trips
for lag in (1, 2, 24, 168):
    dem[f"lag_{lag}"] = g.shift(lag)
dem["roll_24"] = g.transform(lambda s: s.shift(1).rolling(24).mean())
dem["hour"], dem["dow"] = dem.ts.dt.hour, dem.ts.dt.dayofweek
dem["is_holiday"] = (dem.ts.dt.normalize().isin(HOLIDAYS) | (dem.dow >= 5)).astype(int)
dem = dem.dropna().reset_index(drop=True)
dem.to_parquet("gold/features_zone_hour.parquet")
print("Зон для прогнозу попиту:", len(zones_m), "| рядків ознак попиту:", len(dem))
print(dem.head().to_string())

# 3. Модель 1: прогноз часу прибуття (тривалості поїздки)
ETA_X = ["PULocationID", "DOLocationID", "hour", "dow", "is_holiday", "distance", "centroid_miles", "same_zone",
         "pair_median"]
tr, te = trip_feat[trip_feat.pickup < SPLIT].copy(), trip_feat[trip_feat.pickup >= SPLIT].copy()
# кодування пари зон медіанною тривалістю, порахованою лише на навчальних даних
pair = tr.groupby(["PULocationID", "DOLocationID"]).duration.median()


def pair_median(df):
    v = df.set_index(["PULocationID", "DOLocationID"]).index.map(pair).to_numpy(dtype=float)
    return np.where(np.isnan(v), tr.duration.median(), v)


tr["pair_median"], te["pair_median"] = pair_median(tr), pair_median(te)
tr_s = tr.sample(250000, random_state=42)
print("Навчання:", len(tr), "(вибірка", len(tr_s), ") | тест:", len(te))
base = te.pair_median.to_numpy()
lin = LinearRegression().fit(tr_s[["distance", "hour", "is_holiday"]], tr_s.duration)
hgb_eta = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=42)
hgb_eta.fit(tr_s[ETA_X], tr_s.duration)
eta_pred = {"Медіана для пари зон": base,
            "Лінійна регресія": lin.predict(te[["distance", "hour", "is_holiday"]]),
            "Градієнтний бустинг": hgb_eta.predict(te[ETA_X])}
eta_tab = pd.DataFrame({k: metrics(te.duration, v) for k, v in eta_pred.items()}).T
eta_tab["MAPE, %"] = [np.mean(np.abs(te.duration - v) / te.duration) * 100 for v in eta_pred.values()]
print(eta_tab.round(3).to_string())

imp = permutation_importance(hgb_eta, te[ETA_X].sample(20000, random_state=1),
                             te.duration.sample(20000, random_state=1), n_repeats=3, random_state=1)
imp = pd.Series(imp.importances_mean, index=ETA_X).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
s = te.sample(5000, random_state=2)
ax[0].scatter(s.duration, hgb_eta.predict(s[ETA_X]), s=4, alpha=0.3)
ax[0].plot([0, 90], [0, 90], "r--")
ax[0].set(xlim=(0, 90), ylim=(0, 90), xlabel="Фактична тривалість, хв", ylabel="Прогноз, хв",
          title="Прогноз часу прибуття на тестовому тижні")
ax[1].barh(imp.index, imp.values)
ax[1].set(title="Важливість ознак (permutation importance)", xlabel="Зростання MAE, хв")
save(fig, "k_eta")

# 4. Модель 2: прогноз завантаження зон на наступну годину
DEM_X = ["PULocationID", "hour", "dow", "is_holiday", "lag_1", "lag_2", "lag_24", "lag_168", "roll_24"]
dtr, dte = dem[dem.ts < SPLIT], dem[dem.ts >= SPLIT]
hgb_dem = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        categorical_features=[0], loss="poisson", random_state=42)
hgb_dem.fit(dtr[DEM_X], dtr.trips)
dem_pred = {"Тиждень тому (lag 168)": dte.lag_168, "Добу тому (lag 24)": dte.lag_24,
            "Градієнтний бустинг": hgb_dem.predict(dte[DEM_X])}
dem_tab = pd.DataFrame({k: metrics(dte.trips, v) for k, v in dem_pred.items()}).T
print(dem_tab.round(3).to_string())

city = dte.assign(pred=dem_pred["Градієнтний бустинг"]).groupby("ts")[["trips", "pred"]].sum()
top_zone = busy.index[0]
zz = dte[dte.PULocationID == top_zone].assign(pred=hgb_dem.predict(dte.loc[dte.PULocationID == top_zone, DEM_X]))
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(city.index, city.trips, label="факт")
ax[0].plot(city.index, city.pred, "--", label="прогноз")
ax[0].set_title(f"Попит по всіх {len(zones_m)} зонах, тестовий тиждень")
zn = z.set_index("LocationID").Zone[top_zone]
ax[1].plot(zz.ts, zz.trips, label="факт")
ax[1].plot(zz.ts, zz.pred, "--", label="прогноз")
ax[1].set_title(f"Зона {zn}")
for a in ax:
    a.legend()
    a.set_ylabel("Поїздок за годину")
save(fig, "k_demand")

# 5. Аномалії попиту за залишками прогнозу (покроковий, як у потоці)
# Модель перенавчається щотижня і прогнозує тільки наступний тиждень (walk-forward)
res = []
for start in pd.to_datetime(["2019-01-15", "2019-01-22", "2019-01-29"]):
    end = start + pd.Timedelta(days=7)
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                      categorical_features=[0], loss="poisson", random_state=42)
    hist = dem[dem.ts < start]
    m.fit(hist[DEM_X], hist.trips)
    fut = dem[(dem.ts >= start) & (dem.ts < end)]
    res.append(fut.assign(pred=m.predict(fut[DEM_X])))
res = pd.concat(res).groupby("ts")[["trips", "pred"]].sum()
res["resid"] = res.trips - res.pred
sigma = res.resid.iloc[:48].std()                          # σ за першу добу вікна
res["z"] = res.resid / res.resid.rolling(72, min_periods=24).std().shift(1).fillna(sigma)
res["anomaly"] = res.z.abs() > 3
print("Годин-аномалій:", int(res.anomaly.sum()))
print(res[res.anomaly].round(1).to_string())
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(res.index, res.trips, label="факт")
ax.plot(res.index, res.pred, "--", label="прогноз")
a = res[res.anomaly]
ax.scatter(a.index, a.trips, s=80, facecolors="none", edgecolors="red", linewidths=2, label="аномалія |z| > 3")
ax.set(title="Виявлення аномалій попиту за залишками прогнозу (15-31 січня)", ylabel="Поїздок за годину")
ax.legend()
save(fig, "k_anomaly_taxi")

# 6. Порівняння потокових детекторів на розміченому бенчмарку NAB
from river import anomaly, preprocessing

nab = pd.read_csv("midz_data/anomaly_benchmark/nab_nyc_taxi.csv", parse_dates=["timestamp"])
win = pd.read_csv("midz_data/anomaly_benchmark/nab_nyc_taxi_anomaly_windows.csv",
                  parse_dates=["window_start", "window_end"])
nab["label"] = False
for _, w in win.iterrows():
    nab.loc[nab.timestamp.between(w.window_start, w.window_end), "label"] = True
nab["slot"] = nab.timestamp.dt.hour * 2 + nab.timestamp.dt.minute // 30
nab["dow"] = nab.timestamp.dt.dayofweek
WARM = 48 * 28                                            # 4 тижні розігріву без тривог


def z_rolling(v, w=48 * 7):
    mu, sd = v.rolling(w).mean().shift(1), v.rolling(w).std().shift(1)
    return ((v - mu) / sd).abs()


def z_seasonal(df, weeks=4):
    # відхилення від медіани того самого слоту тижня за попередні 4 тижні
    lags = pd.concat([df.value.shift(336 * k) for k in range(1, weeks + 1)], axis=1)
    resid = df.value - lags.median(axis=1)
    mad = resid.abs().rolling(336).median().shift(1)
    return (resid / (1.4826 * mad)).abs()


scores = {"Ковзна z-оцінка": z_rolling(nab.value), "Сезонна z-оцінка (MAD)": z_seasonal(nab)}
X = np.c_[nab.value, np.sin(2 * np.pi * nab.slot / 48), np.cos(2 * np.pi * nab.slot / 48), nab.dow >= 5]
iso = IsolationForest(n_estimators=200, contamination="auto", random_state=0).fit(X[:WARM])
scores["Isolation Forest"] = pd.Series(-iso.score_samples(X), index=nab.index)

hst = preprocessing.MinMaxScaler() | anomaly.HalfSpaceTrees(n_trees=25, height=8, window_size=336, seed=7)
hs = []
for row in nab.itertuples():                              # справжня потокова обробка по одній точці
    x = {"value": row.value, "s": np.sin(2 * np.pi * row.slot / 48), "c": np.cos(2 * np.pi * row.slot / 48)}
    hs.append(hst.score_one(x))
    hst.learn_one(x)
scores["Half-Space Trees (river)"] = pd.Series(hs, index=nab.index)


def evaluate(score, q=0.99):
    thr = score.iloc[WARM:WARM + 48 * 14].quantile(q) if score.iloc[:WARM].isna().all() else \
        score.iloc[:WARM].dropna().quantile(q)
    alarm = (score > thr) & (nab.index >= WARM)
    found, delays = 0, []
    for _, w in win.iterrows():
        hit = nab[alarm & nab.timestamp.between(w.window_start, w.window_end)]
        if len(hit):
            found += 1
            delays.append((hit.timestamp.iloc[0] - w.window_start).total_seconds() / 3600)
    fp = int((alarm & ~nab.label).sum())
    tp = int((alarm & nab.label).sum())
    return {"Вікон знайдено": f"{found} з {len(win)}", "Хибних тривог": fp,
            "Precision": tp / max(tp + fp, 1), "Затримка, год": np.mean(delays) if delays else np.nan}, alarm


nab_tab, alarms = {}, {}
for k, sc in scores.items():
    nab_tab[k], alarms[k] = evaluate(sc)
nab_tab = pd.DataFrame(nab_tab).T
print(nab_tab.to_string())
fig, axes = plt.subplots(len(scores), 1, figsize=(13, 9), sharex=True)
for a, (k, al) in zip(axes, alarms.items()):
    a.plot(nab.timestamp, nab.value, lw=0.5, color="gray")
    for _, w in win.iterrows():
        a.axvspan(w.window_start, w.window_end, color="orange", alpha=0.3)
    a.scatter(nab.timestamp[al], nab.value[al], s=8, color="red")
    a.set_title(k, fontsize=10)
save(fig, "k_nab")

# 7. Рекомендації подачі автомобілів (оптимізація маршрутів)
zn = z.set_index("LocationID")
last = dte[dte.ts == dte.ts.max()].assign(pred=hgb_dem.predict(dte.loc[dte.ts == dte.ts.max(), DEM_X]))
rec = (last.nlargest(5, "pred")[["PULocationID", "pred"]]
       .assign(Zone=lambda d: d.PULocationID.map(zn.Zone), Borough=lambda d: d.PULocationID.map(zn.Borough)))
print("Рекомендовані зони на", dte.ts.max() + pd.Timedelta(hours=1))
print(rec.round(1).to_string(index=False))
pair_id = (75, 236) if ((te.PULocationID == 75) & (te.DOLocationID == 236)).any() else tuple(
    te.groupby(["PULocationID", "DOLocationID"]).size().idxmax())
probe = pd.DataFrame({"PULocationID": pair_id[0], "DOLocationID": pair_id[1], "hour": range(24), "dow": 2,
                      "is_holiday": 0,
                      "distance": te[(te.PULocationID == pair_id[0]) & (te.DOLocationID == pair_id[1])].distance.median()})
p1, p2 = cent.loc[pair_id[0]], cent.loc[pair_id[1]]
probe["centroid_miles"] = haversine(p1.latitude, p1.longitude, p2.latitude, p2.longitude)
probe["same_zone"] = 0
probe["pair_median"] = pair.get(pair_id, tr.duration.median())
probe["eta"] = hgb_eta.predict(probe[ETA_X])
best = probe.loc[probe.eta.idxmin()]
print(f"Маршрут {zn.Zone[pair_id[0]]} -> {zn.Zone[pair_id[1]]}: найшвидше о {int(best.hour)}:00 "
      f"({best.eta:.1f} хв), найповільніше о {int(probe.loc[probe.eta.idxmax(), 'hour'])}:00 ({probe.eta.max():.1f} хв)")
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(probe.hour, probe.eta)
ax.set(title=f"Прогноз тривалості {zn.Zone[pair_id[0]]} → {zn.Zone[pair_id[1]]} за годиною виїзду (середа)",
       xlabel="Година виїзду", ylabel="Тривалість, хв")
save(fig, "k_route")

# 8. Реєстрація моделей у MLflow
mlflow.set_experiment("nyc-green-taxi")
for name, model, tab, X_cols, tab_X, params in [
        ("eta", hgb_eta, eta_tab, ETA_X, te[ETA_X], {"max_iter": 300, "max_leaf_nodes": 63, "train_rows": len(tr_s)}),
        ("demand", hgb_dem, dem_tab, DEM_X, dte[DEM_X], {"max_iter": 400, "max_leaf_nodes": 31, "loss": "poisson"})]:
    with mlflow.start_run(run_name=f"{name}_hgb") as run:
        mlflow.log_params({**params, "features": ",".join(X_cols), "split": str(SPLIT.date())})
        best_row = tab.loc["Градієнтний бустинг"]
        mlflow.log_metrics({"MAE": best_row.MAE, "RMSE": best_row.RMSE, "R2": best_row.R2})
        mlflow.sklearn.log_model(model, name="model", registered_model_name=f"taxi_{name}",
                                 serialization_format="cloudpickle", input_example=tab_X.head(3))
        print(name, "run_id:", run.info.run_id)
with mlflow.start_run(run_name="anomaly_detectors"):
    for k, row in nab_tab.iterrows():
        mlflow.log_metric(f"precision_{k[:12].replace(' ', '_')}", float(row.Precision))
print([(m.name, m.latest_versions[0].version) for m in mlflow.MlflowClient().search_registered_models()])

# 9. Конвеєр прогнозування (inference): нова година -> прогноз -> тривога -> Gold
def inference(hour_features, model_uri="models:/taxi_demand/latest", z_limit=3.0, sigma_hist=None):
    model = mlflow.sklearn.load_model(model_uri)
    out = hour_features.assign(pred=model.predict(hour_features[DEM_X]))
    total, pred = out.trips.sum(), out.pred.sum()
    sigma_hist = sigma_hist or res.resid.std()
    out["city_alert"] = abs(total - pred) / sigma_hist > z_limit
    out.to_parquet("gold/predictions_latest.parquet")
    return out


demo = inference(dte[dte.ts == pd.Timestamp("2019-01-31 18:00")])
print(demo[["PULocationID", "trips", "pred"]].assign(pred=lambda d: d.pred.round(1)).head(8).to_string(index=False))
print("Тривога по місту:", bool(demo.city_alert.iloc[0]))
