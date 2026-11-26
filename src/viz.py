"""Візуалізація результатів шару Gold."""
import matplotlib.pyplot as plt
import pyspark.sql.functions as F


def plot_borough_hour(silver):
    """Теплова карта: кількість поїздок за районом посадки і годиною доби."""
    pdf = (silver.where(F.col("pu_borough").isin("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"))
                 .groupBy("pu_borough").pivot("pickup_hour", list(range(24))).count()
                 .toPandas().set_index("pu_borough").fillna(0))
    fig, ax = plt.subplots(figsize=(12, 3.5))
    im = ax.imshow(pdf.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(pdf.index)), pdf.index)
    ax.set_xticks(range(24))
    ax.set_xlabel("Година посадки")
    ax.set_title("Кількість поїздок за районом і годиною")
    fig.colorbar(im, ax=ax, label="поїздок")
    fig.tight_layout()
    return fig


def plot_daily(daily):
    """Денна кількість поїздок, ковзне середнє і дні-аномалії."""
    pdf = daily.toPandas()
    an = pdf[pdf.is_anomaly == True]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(pdf.pickup_date, pdf.trips, marker="o", label="поїздок за день")
    ax.plot(pdf.pickup_date, pdf.rolling_mean, "--", label="ковзне середнє за 7 днів")
    ax.scatter(an.pickup_date, an.trips, s=120, facecolors="none", edgecolors="red",
               linewidths=2, label="аномалія (|z| > 2)", zorder=5)
    ax.set_title("Поїздки за днями, січень 2019")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_top_zones(top):
    """Горизонтальна діаграма топ-зон посадки."""
    pdf = top.toPandas().iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(pdf.pu_zone + " (" + pdf.pu_borough + ")", pdf.trips)
    ax.set_xlabel("Кількість поїздок")
    ax.set_title("Найпопулярніші зони посадки")
    fig.tight_layout()
    return fig
