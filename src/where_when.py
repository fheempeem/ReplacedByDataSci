"""Where is traffic heavy and when?   python src/where_when.py

Two questions, daytime only (07-18), camera-hours with at least 3 images (this also removes the 27 Aug morning outage):
  1 where   which cameras are busy AND stay busy all day ("chronic"), and which are busy only at their peak
  2 when    the hour each camera peaks (weekday vs weekend) and the weekday rhythm of the whole city
Writes docs/where_when/*.png, docs/where_when/where_when_numbers.json and docs/where_when/chronic_cameras.csv. Write-up: docs/where_when.md.

Why not rank cameras by the congestion index: it is scaled to each camera's own 95th percentile, so every camera ends up with
the same maximum. Volume is vehicles per image (it depends on what the camera sees, so it is a rough ranking), "flatness" is how
little a camera's weekday profile swings across the hours.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from camera_names import display_names
from common import EXPORT_DIR, ROOT

OUT = ROOT / "docs" / "where_when"
HOURS = list(range(7, 19))
MIN_IMAGES = 3
BLUE, ORANGE, GREY, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#c8493b"
plt.rcParams.update({"font.family": ["Leelawadee UI", "Tahoma", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "figure.dpi": 100})
K: dict = {}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print("  saved", name)


def chronic(d: pd.DataFrame) -> pd.DataFrame:
    wk = d[~d["is_weekend"]]
    hr = wk.groupby(["camera_id", "hour_of_day"])["avg_vehicles"].mean().unstack().reindex(columns=HOURS)
    t = pd.DataFrame({"vehicles": wk.groupby("camera_id")["avg_vehicles"].mean(), "hourly_cv": hr.std(axis=1) / hr.mean(axis=1)})
    t["busy"] = t["vehicles"] >= t["vehicles"].quantile(0.75)
    t["flat"] = t["hourly_cv"] <= t["hourly_cv"].median()
    t["type"] = np.select([t.busy & t.flat, t.busy & ~t.flat, ~t.busy & t.flat], ["busy all day", "busy at peaks only", "quiet all day"], "quiet, peaky")
    t = t.sort_values("vehicles", ascending=False)
    K["chronic"] = {
        "weekdays": int(wk["service_date"].nunique()), "n_cameras": int(len(t)), "vehicles_q75": float(t["vehicles"].quantile(0.75)),
        "hourly_cv_median": float(t["hourly_cv"].median()), "counts": t["type"].value_counts().to_dict(),
        "busy_all_day": list(t.index[t["type"] == "busy all day"]), "busy_peaks_only": list(t.index[t["type"] == "busy at peaks only"]),
        "top5": [(c, round(float(t.at[c, "vehicles"]), 1)) for c in t.index[:5]],
        "spearman_vehicles_vs_cv": float(t[["vehicles", "hourly_cv"]].corr("spearman").iloc[0, 1]),
    }
    return t


def chart_chronic(t: pd.DataFrame, names: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    colors = {"busy all day": RED, "busy at peaks only": ORANGE, "quiet all day": GREY, "quiet, peaky": BLUE}
    for k, g in t.groupby("type"):
        a.scatter(g["hourly_cv"], g["vehicles"], s=34, color=colors[k], label=f"{k} ({len(g)})", alpha=0.85)
    a.axhline(t["vehicles"].quantile(0.75), color=GREY, ls=":")
    a.axvline(t["hourly_cv"].median(), color=GREY, ls=":")
    for c in t.index[:3]:
        a.annotate(c, (t.at[c, "hourly_cv"], t.at[c, "vehicles"]), xytext=(4, 3), textcoords="offset points", fontsize=8)
    a.set(xlabel="how much the weekday profile swings across hours (coefficient of variation)", ylabel="vehicles per image, weekday daytime",
          title="Busy cameras that stay busy all day")
    a.legend(loc="upper right", fontsize=8, frameon=False)
    top = t.head(15).iloc[::-1]
    b.barh([f"{c}  {names.get(c, '')[:26]}" for c in top.index], top["vehicles"], color=[colors[x] for x in top["type"]])
    b.set(xlabel="vehicles per image, weekday daytime", title="15 busiest cameras")
    b.tick_params(axis="y", labelsize=8)
    save(fig, "01_busy_all_day")


def rush(d: pd.DataFrame) -> None:
    out = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for label, sub, col in [("weekday", d[~d["is_weekend"]], BLUE), ("weekend", d[d["is_weekend"]], ORANGE)]:
        prof = sub.groupby(["camera_id", "hour_of_day"])["congestion_index"].mean().unstack().reindex(columns=HOURS)
        prof = prof[prof.notna().sum(axis=1) >= 10]
        pk = prof.idxmax(axis=1)
        cnt = pk.value_counts().reindex(HOURS, fill_value=0)
        a.plot(HOURS, cnt.values, marker="o", color=col, label=f"{label} ({sub['service_date'].nunique()} days)")
        out[label] = {"n_cameras": int(len(pk)), "peak_hour_counts": {int(h): int(n) for h, n in cnt.items()},
                      "peak_7_9": int(pk.between(7, 9).sum()), "peak_10_15": int(pk.between(10, 15).sum()), "peak_16_18": int(pk.between(16, 18).sum()),
                      "peak_11_14": int(pk.between(11, 14).sum())}
        if label == "weekday":
            band = pd.DataFrame({"m": prof.mean(), "lo": prof.quantile(0.1), "hi": prof.quantile(0.9)})
            b.fill_between(HOURS, band["lo"], band["hi"], color=BLUE, alpha=0.18, label="middle 80% of cameras")
            b.plot(HOURS, band["m"], color=BLUE, lw=2, label="average camera")
            out["weekday_city_index"] = {int(h): round(float(v), 3) for h, v in band["m"].items()}
            width = (prof.div(prof.max(axis=1), axis=0) >= 0.9).sum(axis=1)
            out["median_peak_width_hours"] = float(width.median())
    a.set(xlabel="hour of day", ylabel="number of cameras", title="Hour when each camera peaks", xticks=HOURS)
    a.legend(frameon=False)
    b.set(xlabel="hour of day", ylabel="congestion index (1 = the camera's own busy level)", title="Weekday rhythm", xticks=HOURS)
    b.legend(frameon=False, loc="lower right")
    K["rush"] = out
    save(fig, "02_rush_hours")


def main() -> None:
    h = pd.read_parquet(EXPORT_DIR / "camera_hourly.parquet")
    cp = pd.read_parquet(EXPORT_DIR / "camera_profile.parquet")
    d = h[(h["light_group"] == "day") & (h["n_images"] >= MIN_IMAGES) & h["hour_of_day"].isin(HOURS)].copy()
    K["rows_used"] = int(len(d))
    names = display_names(cp)
    t = chronic(d)
    chart_chronic(t, names)
    rush(d)
    (OUT / "where_when_numbers.json").write_text(json.dumps(K, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    t.assign(name=t.index.map(names)).round(3).to_csv(OUT / "chronic_cameras.csv", encoding="utf-8-sig")
    print(json.dumps(K, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
