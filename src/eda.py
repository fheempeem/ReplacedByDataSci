"""Exploratory data analysis (EDA): 15 charts + key numbers from silver and gold.   python src/eda.py

Writes docs/eda/NN_name.png and docs/eda/key_numbers.json. The write-up lives in docs/eda.md; the photo gallery is made
by src/eda_gallery.py (images stay in data/, they are not meant for version control).

Five questions: 1 how complete is the data, 2 how good are the images, 3 what does traffic look like,
4 how do rain / PM2.5 / places relate to it (first look only, the tested effects are in analysis.py), 5 where are the cameras.
Charts are English; explanations are in docs/eda.md.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import EXPORT_DIR, ROOT, open_catalog

OUT = ROOT / "docs" / "eda"
EXPECTED_PER_CAMERA = 6 * 15 * 7  # one image every 10 min, 06:00-20:59, 7 days (hour 21 holds only the stray frame at 21:00)
BLUE, ORANGE, GREY, GREEN, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#3a9d6e", "#c8493b"
PLOT_RC = {
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100,
}
plt.rcParams.update(PLOT_RC)
KEY: dict = {}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print("  saved", name)


def load():
    h = pd.read_parquet(EXPORT_DIR / "camera_hourly.parquet")
    h["weekday"] = pd.to_datetime(h["service_date"]).dt.day_of_week  # 0 = Monday (the stored `dow` counts from Sunday = 0)
    cp = pd.read_parquet(EXPORT_DIR / "camera_profile.parquet")
    cov = pd.read_parquet(EXPORT_DIR / "image_coverage.parquet")
    audit = pd.read_parquet(EXPORT_DIR / "pipeline_audit.parquet")
    con = open_catalog().connection
    per_hour = con.sql(
        """SELECT strftime(b.captured_at, '%Y-%m-%d') AS d, CAST(strftime(b.captured_at, '%H') AS INT) AS hr,
                  l.light_regime AS regime, COUNT(*) AS n
           FROM bkk.bronze.cctv_images b LEFT JOIN bkk.silver.light_regime l USING (image_id) GROUP BY 1, 2, 3"""
    ).df()
    scan = con.sql("SELECT reason, COUNT(*) AS n FROM bkk.silver.image_scan WHERE reason IS NOT NULL GROUP BY 1 ORDER BY 2 DESC").df()
    return h, cp, cov, audit, per_hour, scan


# ----------------------------------------------------------------------------------------------- 1. completeness
def chart_01(per_hour):
    by_day = per_hour.groupby("d")["n"].sum()
    grid = per_hour.groupby(["hr", "d"])["n"].sum().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    bars = ax[0].bar([d[5:] for d in by_day.index], by_day.values, color=BLUE)
    low = by_day.idxmin()
    bars[list(by_day.index).index(low)].set_color(RED)
    for b, v in zip(bars, by_day.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", fontsize=8)
    ax[0].set(title="Images received per day", ylabel="images", ylim=(0, by_day.max() * 1.12))
    ax[0].tick_params(axis="x", rotation=45)
    im = ax[1].imshow(grid.values, aspect="auto", cmap="Blues", origin="lower")
    ax[1].set(title="Images received, hour x day (all 100 cameras)", yticks=range(len(grid.index)), xticks=range(len(grid.columns)))
    ax[1].set_yticklabels([f"{h:02d}" for h in grid.index], fontsize=7)
    ax[1].set_xticklabels([c[5:] for c in grid.columns], rotation=45, fontsize=8)
    ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], label="images")
    save(fig, "01_images_per_day_and_hour")
    full = grid.drop(columns=low).median(axis=1)
    KEY["images_by_day"] = by_day.to_dict()
    KEY["lowest_day"] = {"date": low, "images": int(by_day.min()), "typical": int(by_day.drop(low).median())}
    KEY["lowest_day_hour_ratio"] = (grid[low] / full).round(2).to_dict()
    KEY["hours_with_images"] = [int(grid.index.min()), int(grid.index.max())]


def chart_02(cov):
    per_cam = cov.groupby("camera_id")["n_received"].sum()
    pct = per_cam / EXPECTED_PER_CAMERA * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(pct, bins=np.arange(95, 100.75, 0.25), color=BLUE)
    ax.axvline(pct.median(), color=ORANGE, lw=2, label=f"median {pct.median():.1f}%")
    ax.set(title="Share of the expected 630 images each camera delivered", xlabel="% of expected (6 per hour, 06-20 h, 7 days)", ylabel="cameras")
    ax.legend()
    save(fig, "02_camera_completeness")
    KEY["images_per_camera"] = {"min": int(per_cam.min()), "median": int(per_cam.median()), "max": int(per_cam.max())}
    KEY["completeness_pct"] = {"min": round(pct.min(), 1), "median": round(pct.median(), 1), "max": round(pct.max(), 1)}
    KEY["total_images"] = int(per_cam.sum())


# ----------------------------------------------------------------------------------------------- 2. image quality
def chart_03(audit, scan):
    total = int(audit.loc[audit["stage"] == "bronze.cctv_images", "n_rows"].iloc[0])
    pick = {"blank white frame": "silver.rejected_images", "frozen frame": "silver.image_features (frozen)", "glitch / test card": "silver.image_scan (excluded)"}
    vals = {k: int(audit.loc[audit["stage"] == v, "n_rows"].iloc[0]) for k, v in pick.items()}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].barh(list(vals), list(vals.values()), color=[GREY, ORANGE, RED])
    for i, v in enumerate(vals.values()):
        ax[0].text(v + 8, i, f"{v}  ({v / total * 100:.1f}%)", va="center", fontsize=9)
    ax[0].set(title=f"Images set aside, of {total:,} received", xlim=(0, max(vals.values()) * 1.45), xlabel="images")
    ax[0].invert_yaxis()
    ax[1].barh(scan["reason"], scan["n"], color=RED)
    for i, v in enumerate(scan["n"]):
        ax[1].text(v + 1, i, str(v), va="center", fontsize=9)
    ax[1].set(title="Glitch / unusable images by reason", xlabel="images", xlim=(0, scan["n"].max() * 1.2))
    ax[1].invert_yaxis()
    save(fig, "03_images_set_aside")
    KEY["set_aside"] = vals
    KEY["glitch_reasons"] = dict(zip(scan["reason"], scan["n"].astype(int)))
    KEY["received"] = total


def chart_04(per_hour):
    t = per_hour.assign(regime=per_hour["regime"].fillna("unknown")).groupby(["hr", "regime"])["n"].sum().unstack(fill_value=0)
    t = t.div(t.sum(axis=1), axis=0) * 100
    order = [c for c in ["day", "twilight", "night", "unknown"] if c in t]
    colors = {"day": "#f1c40f", "twilight": ORANGE, "night": "#34495e", "unknown": GREY}
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(t))
    for c in order:
        ax.bar(t.index, t[c], bottom=bottom, color=colors[c], label=c)
        bottom += t[c].values
    ax.set(title="Light regime of the images by hour of day", xlabel="hour (Bangkok time)", ylabel="% of images", xticks=t.index)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "04_light_by_hour")
    tot = per_hour.assign(regime=per_hour["regime"].fillna("unknown")).groupby("regime")["n"].sum()
    KEY["light_regime_share_pct"] = (tot / tot.sum() * 100).round(1).to_dict()


# ----------------------------------------------------------------------------------------------- 3. traffic
def chart_05(h):
    g = h.groupby(["hour_of_day", "is_weekend"])["avg_vehicles"].agg(["mean", "sem"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    for wk, color, lab in [(False, BLUE, "weekday"), (True, ORANGE, "weekend")]:
        s = g[g["is_weekend"] == wk]
        ax.plot(s["hour_of_day"], s["mean"], color=color, lw=2, label=lab)
        ax.fill_between(s["hour_of_day"], s["mean"] - 1.96 * s["sem"], s["mean"] + 1.96 * s["sem"], color=color, alpha=0.15)
    ax.axvspan(18, 21.5, color=GREY, alpha=0.15)
    ax.text(19.8, ax.get_ylim()[1] * 0.93, "dusk / night:\nYOLO under-counts", ha="center", fontsize=8, color="#444")
    ax.set(title="Average vehicles per image by hour", xlabel="hour (Bangkok time)", ylabel="vehicles per image", xticks=range(6, 22))
    ax.legend()
    save(fig, "05_vehicles_by_hour_daytype")
    hh = h.groupby("hour_of_day")["avg_vehicles"].mean()
    KEY["peak_hour_all"] = int(hh.idxmax())
    KEY["vehicles_by_hour"] = hh.round(1).to_dict()
    KEY["weekday_vs_weekend_ci"] = h.groupby("is_weekend")["congestion_index"].mean().round(3).to_dict()


def chart_06(h):
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    d = h.groupby(["weekday", "hour_of_day"])["avg_vehicles"].mean().unstack()
    dates = h.groupby("weekday")["service_date"].first()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(d.values, aspect="auto", cmap="YlOrRd")
    ax.set(title="Average vehicles per image, weekday x hour", xticks=range(len(d.columns)), yticks=range(7))
    ax.set_xticklabels([f"{c:02d}" for c in d.columns], fontsize=8)
    ax.set_yticklabels([f"{names[i]} {dates[i][5:]}" for i in d.index])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="vehicles")
    save(fig, "06_weekday_hour_heatmap")
    KEY["vehicles_by_weekday"] = {names[i]: round(v, 1) for i, v in h.groupby("weekday")["avg_vehicles"].mean().items()}


def chart_07(h):
    cols = ["avg_car", "avg_motorcycle", "avg_bus", "avg_truck"]
    m = h.groupby("light_group")[cols].mean().loc[["day", "dark"]]
    colors = [BLUE, ORANGE, GREEN, RED]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bottom = np.zeros(len(m))
    for c, color in zip(cols, colors):
        ax.bar(m.index, m[c], bottom=bottom, color=color, label=c.replace("avg_", ""))
        bottom += m[c].values
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.15, f"{tot:.1f}", ha="center", fontsize=9)
    ax.set(title="Vehicle mix per image: day vs dusk/night", ylabel="vehicles per image")
    ax.set_xticks([0, 1], ["day", "dusk / night"])
    ax.legend()
    save(fig, "07_vehicle_mix")
    day = h[h["light_group"] == "day"][cols].mean()
    KEY["vehicle_mix_day_pct"] = (day / day.sum() * 100).round(1).rename(lambda s: s.replace("avg_", "")).to_dict()


def chart_08(cp):
    d = cp.sort_values("avg_vehicles_day", ascending=False)
    pick = pd.concat([d.head(10), d.tail(10)])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([f"ID {c}" for c in pick["camera_id"]], pick["avg_vehicles_day"], color=[BLUE] * 10 + [GREY] * 10)
    ax.invert_yaxis()
    ax.set(title="Busiest and quietest cameras (daytime vehicles per image)", xlabel="vehicles per image")
    save(fig, "08_top_bottom_cameras")
    KEY["busiest"] = d.head(5)[["camera_id", "avg_vehicles_day"]].round(1).to_dict("records")
    KEY["quietest"] = d.tail(3)[["camera_id", "avg_vehicles_day"]].round(1).to_dict("records")


def chart_09(cp):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(cp["avg_vehicles_day"], bins=25, color=BLUE)
    ax[0].axvline(cp["avg_vehicles_day"].median(), color=ORANGE, lw=2, label=f"median {cp['avg_vehicles_day'].median():.1f}")
    ax[0].set(title="Cameras by average daytime vehicles", xlabel="vehicles per image", ylabel="cameras")
    ax[0].legend()
    pk = cp["peak_hour_day"].value_counts().sort_index()
    ax[1].bar(pk.index, pk.values, color=BLUE)
    ax[1].set(title="Peak daytime hour of each camera", xlabel="hour", ylabel="cameras", xticks=pk.index)
    save(fig, "09_camera_level_spread")
    KEY["camera_avg_vehicles_day"] = cp["avg_vehicles_day"].describe().round(1).to_dict()
    KEY["peak_hour_cameras"] = {int(k): int(v) for k, v in pk.items()}


# ----------------------------------------------------------------------------------------------- 4. rain, PM2.5, places
def chart_10(h):
    t = h.groupby("hour_local")[["rain_mm", "pm2_5"]].mean()
    t = t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="h"))  # no data between 22:00 and 06:00: leave gaps instead of straight lines
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax[0].plot(t.index, t["rain_mm"], color=BLUE, lw=1.2)
    ax[0].set(title="Rain (Open-Meteo, mean over the cameras)", ylabel="mm per hour")
    ax[1].plot(t.index, t["pm2_5"], color=ORANGE, lw=1.2)
    ax[1].set(title="PM2.5 (CAMS model)", ylabel="ug/m3")
    save(fig, "10_rain_and_pm25_timeline")
    KEY["rain_share_camera_hours_ge_1mm_pct"] = round((h["rain_mm"] >= 1).mean() * 100, 1)
    KEY["pm25"] = h["pm2_5"].describe().round(1).to_dict()
    KEY["pm25_distinct_values_per_hour"] = int(h.groupby("hour_local")["pm2_5"].nunique().median())


def chart_11(day):
    bins = [(-1, 0.1, "dry\n(<0.1 mm)"), (0.1, 1, "drizzle\n(0.1-1)"), (1, 5, "rain\n(1-5)"), (5, 1e9, "heavy\n(>5)")]
    groups = [day.loc[(day["rain_mm"] >= lo) & (day["rain_mm"] < hi), "congestion_index"].dropna() for lo, hi, _ in bins]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(groups, tick_labels=[f"{b[2]}\nn={len(g):,}" for b, g in zip(bins, groups)], showmeans=True, patch_artist=True,
               boxprops={"facecolor": "#dce8f5"}, medianprops={"color": ORANGE})
    ax.set(title="Daytime congestion index by rain (raw, no adjustment)", ylabel="congestion index")
    save(fig, "11_congestion_by_rain")
    KEY["ci_by_rain_bin_mean"] = {b[2].replace("\n", " "): round(float(g.mean()), 3) for b, g in zip(bins, groups)}
    KEY["ci_by_rain_bin_n"] = {b[2].replace("\n", " "): int(len(g)) for b, g in zip(bins, groups)}


def chart_12(day):
    d = day.dropna(subset=["pm2_5", "congestion_index"]).copy()
    d["q"] = pd.qcut(d["pm2_5"], 5, duplicates="drop")
    g = d.groupby("q", observed=True).agg(pm=("pm2_5", "mean"), ci=("congestion_index", "mean"), sem=("congestion_index", "sem"), n=("pm2_5", "size"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(g["pm"], g["ci"], yerr=1.96 * g["sem"], marker="o", color=BLUE, capsize=3)
    ax.set(title="Daytime congestion index by PM2.5 fifths (raw)", xlabel="mean PM2.5 of the fifth (ug/m3)", ylabel="congestion index")
    save(fig, "12_congestion_by_pm25")
    KEY["ci_by_pm25_fifth"] = [{"pm25": round(r.pm, 1), "ci": round(r.ci, 3), "n": int(r.n)} for r in g.itertuples()]


def chart_13(cp):
    cols = ["n_school", "n_university", "n_hospital", "n_mall", "n_market", "n_bus_stop", "n_rail_station", "n_traffic_signal"]
    r = cp[cols + ["avg_vehicles_day"]].corr(method="spearman")["avg_vehicles_day"].drop("avg_vehicles_day").sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([c.replace("n_", "").replace("_", " ") for c in r.index], r.values, color=[BLUE if v >= 0 else ORANGE for v in r.values])
    for i, v in enumerate(r.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set(title="Places within 300 m vs daytime vehicles (Spearman, 100 cameras)", xlabel="rank correlation", xlim=(-0.45, 0.4))
    save(fig, "13_places_vs_traffic")
    KEY["poi_spearman"] = r.round(2).to_dict()
    KEY["poi_counts_mean"] = cp[cols].mean().round(1).to_dict()


# ----------------------------------------------------------------------------------------------- 5. cameras on a map
def chart_14(cp):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    labels = {"bma": ("BMA page", BLUE), "nominatim": ("OSM Nominatim", ORANGE), "manual": ("picked by hand", GREEN)}
    for k, (lab, c) in labels.items():
        s = cp[cp["coord_source"] == k]
        ax.scatter(s["lng"], s["lat"], s=30, color=c, label=f"{lab} ({len(s)})", edgecolor="white", lw=0.5)
    ax.set(title="Camera positions by source of the coordinates", xlabel="longitude", ylabel="latitude")
    ax.set_aspect(1 / np.cos(np.radians(13.75)))
    ax.legend()
    save(fig, "14_map_by_source")
    KEY["coord_source"] = cp["coord_source"].value_counts().to_dict()
    KEY["lat_range"] = [round(cp["lat"].min(), 3), round(cp["lat"].max(), 3)]
    KEY["lng_range"] = [round(cp["lng"].min(), 3), round(cp["lng"].max(), 3)]


def chart_15(cp):
    fig, ax = plt.subplots(figsize=(7.2, 6))
    sc = ax.scatter(cp["lng"], cp["lat"], c=cp["avg_vehicles_day"], s=25 + cp["avg_vehicles_day"] * 5, cmap="YlOrRd", edgecolor="#555", lw=0.4)
    ax.set(title="Daytime vehicles per image by location", xlabel="longitude", ylabel="latitude")
    ax.set_aspect(1 / np.cos(np.radians(13.75)))
    fig.colorbar(sc, ax=ax, label="vehicles per image")
    save(fig, "15_map_by_traffic")


def main() -> None:
    h, cp, cov, audit, per_hour, scan = load()
    day = h[h["light_group"] == "day"].copy()
    KEY["camera_hours"] = len(h)
    KEY["day_camera_hours"] = len(day)
    KEY["cameras"] = int(h["camera_id"].nunique())
    chart_01(per_hour); chart_02(cov); chart_03(audit, scan); chart_04(per_hour)
    chart_05(h); chart_06(h); chart_07(h); chart_08(cp); chart_09(cp)
    chart_10(h); chart_11(day); chart_12(day); chart_13(cp)
    chart_14(cp); chart_15(cp)
    (OUT / "key_numbers.json").write_text(json.dumps(KEY, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("done:", len(list(OUT.glob("*.png"))), "charts ->", OUT)


if __name__ == "__main__":
    main()
