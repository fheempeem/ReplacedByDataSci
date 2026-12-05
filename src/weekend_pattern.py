"""Which cameras keep their traffic at the weekend, and does a rail station nearby matter?   python src/weekend_pattern.py

Exploratory (not fixed in advance): the ratio weekend / weekday vehicles per image is compared between cameras with and without
each kind of place within 300 m (OSM, the radius used in gold). Eight kinds of place are tried, so the table also shows
Bonferroni intervals (99.4%); only a result that survives those should be called a finding. Cameras closer than 100 m count
as one site when resampling. Daytime 07-18, camera-hours with >= 3 images, camera 1362 (no verified position) is left out.
Robustness: the same comparison with Sunday only (the weekend day without heavy rain) and Saturday only.
Writes docs/weekend/*.png and docs/weekend/weekend_numbers.json. Write-up: docs/weekend_pattern.md.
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
from school_morning import sites

OUT = ROOT / "docs" / "weekend"
HOURS = list(range(7, 19))
BLUE, ORANGE, GREY, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#c8493b"
PLACES = {"n_rail_station": "rail station", "n_mall": "mall / supermarket", "n_market": "market", "n_school": "school", "n_hospital": "hospital",
          "n_university": "university", "n_traffic_signal": "traffic signal", "n_bus_stop": "bus stop"}
plt.rcParams.update({"font.family": ["Leelawadee UI", "Tahoma", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11})
RNG = np.random.default_rng(4)
K: dict = {}


def boot(t: pd.DataFrame, flag: pd.Series, col: str, n: int = 3000) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Mean(near) - mean(far) with 95% and Bonferroni intervals, resampling sites."""
    groups = {s: g.index.to_numpy() for s, g in t.groupby("site")}
    keys = list(groups)
    est = t.loc[flag, col].mean() - t.loc[~flag, col].mean()
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[keys[i]] for i in RNG.choice(len(keys), len(keys))])
        s, f = t.loc[idx], flag.loc[idx]
        if f.all() or (~f).all():
            continue
        vals.append(s.loc[f, col].mean() - s.loc[~f, col].mean())
    k = len(PLACES)
    return float(est), tuple(np.percentile(vals, [2.5, 97.5])), tuple(np.percentile(vals, [50 * 0.05 / k, 100 - 50 * 0.05 / k]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    h = pd.read_parquet(EXPORT_DIR / "camera_hourly.parquet")
    cp = pd.read_parquet(EXPORT_DIR / "camera_profile.parquet")
    names = display_names(cp)
    d = h[(h["light_group"] == "day") & (h["n_images"] >= 3) & h["hour_of_day"].isin(HOURS)].copy()
    d["weekday_name"] = pd.to_datetime(d["service_date"]).dt.day_name()
    wk = d[~d["is_weekend"]].groupby("camera_id")["avg_vehicles"].mean()
    ratio = {"weekend": d[d["is_weekend"]].groupby("camera_id")["avg_vehicles"].mean() / wk,
             "sunday": d[d["weekday_name"] == "Sunday"].groupby("camera_id")["avg_vehicles"].mean() / wk,
             "saturday": d[d["weekday_name"] == "Saturday"].groupby("camera_id")["avg_vehicles"].mean() / wk}
    r = ratio["weekend"].dropna()
    K["overall"] = {"n_cameras": int(len(r)), "median_ratio": float(r.median()), "quieter_count": int((r < 1).sum()),
                    "busier_count": int((r >= 1).sum()), "min": [r.idxmin(), float(r.min())], "max": [r.idxmax(), float(r.max())],
                    "median_ratio_saturday": float(ratio["saturday"].median()), "median_ratio_sunday": float(ratio["sunday"].median())}
    top_up = r.sort_values(ascending=False).head(8)
    top_down = r.sort_values().head(5)
    K["busier_on_weekend"] = [{"camera": c, "name": names.get(c, ""), "ratio": round(float(v), 2)} for c, v in r[r >= 1].sort_values(ascending=False).items()]
    K["quietest_at_weekend"] = [{"camera": c, "name": names.get(c, ""), "ratio": round(float(v), 2)} for c, v in top_down.items()]

    t = cp.dropna(subset=["lat", "lng"]).set_index("camera_id")
    t = t.join(pd.DataFrame({k: v for k, v in ratio.items()})).dropna(subset=["weekend"]).reset_index()
    t["site"] = sites(t).to_numpy()
    rows = []
    for col, label in PLACES.items():
        flag = t[col] >= 1
        if not 8 <= flag.sum() <= len(t) - 8:
            rows.append({"place": label, "note": "skipped (too few or too many cameras with one)", "n_near": int(flag.sum())})
            continue
        row = {"place": label, "n_near": int(flag.sum()), "n_far": int((~flag).sum()), "mean_near": float(t.loc[flag, "weekend"].mean()),
               "mean_far": float(t.loc[~flag, "weekend"].mean())}
        est, ci, ci_b = boot(t, flag, "weekend")
        row.update({"difference": est, "ci95": ci, "ci_bonferroni": ci_b, "survives_bonferroni": bool(ci_b[0] > 0 or ci_b[1] < 0)})
        for day in ("sunday", "saturday"):
            e2, c2, _ = boot(t.dropna(subset=[day]).reset_index(drop=True), (t.dropna(subset=[day]).reset_index(drop=True)[col] >= 1), day, n=1500)
            row[f"difference_{day}"] = e2
            row[f"ci95_{day}"] = c2
        rows.append(row)
    K["places"] = rows

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
    a.hist(r, bins=24, color=BLUE, alpha=0.85)
    a.axvline(1, color="black", lw=1)
    a.axvline(r.median(), color=RED, ls="--")
    a.text(r.median(), a.get_ylim()[1] * 0.93, f" median {r.median():.2f}", color=RED, fontsize=9)
    a.text(1.02, a.get_ylim()[1] * 0.45, f"{int((r >= 1).sum())} cameras at or above 1", fontsize=8, color=GREY)
    a.set(xlabel="weekend / weekday vehicles per image (1 = no change)", ylabel="cameras", title="Most cameras are quieter at the weekend")
    ok = [x for x in rows if "difference" in x][::-1]
    for i, x in enumerate(ok):
        col = RED if x["place"] == "rail station" else GREY
        b.errorbar(x["difference"], i, xerr=[[x["difference"] - x["ci_bonferroni"][0]], [x["ci_bonferroni"][1] - x["difference"]]], fmt="none", ecolor=col, alpha=0.35, lw=5)
        b.errorbar(x["difference"], i, xerr=[[x["difference"] - x["ci95"][0]], [x["ci95"][1] - x["difference"]]], fmt="o", color=col)
    b.axvline(0, color="black", lw=0.8)
    b.set_yticks(range(len(ok)))
    b.set_yticklabels([f"{x['place']} (n={x['n_near']})" for x in ok])
    b.set(xlabel="weekend/weekday ratio: cameras with the place within 300 m minus others", title="Which nearby places go with a smaller weekend drop?")
    b.text(0.99, 0.02, "thin = 95%, thick = Bonferroni (8 places)", transform=b.transAxes, ha="right", fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "weekend_pattern.png", dpi=150)
    plt.close(fig)
    (OUT / "weekend_numbers.json").write_text(json.dumps(K, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: K[k] for k in ("overall",)}, indent=1))
    for x in rows:
        if "difference" in x:
            print(f"{x['place']:20s} n={x['n_near']:>2} diff {x['difference']:+.3f} 95% [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] bonf [{x['ci_bonferroni'][0]:+.3f},{x['ci_bonferroni'][1]:+.3f}] "
                  f"sun {x['difference_sunday']:+.3f} sat {x['difference_saturday']:+.3f} {'<-- survives' if x['survives_bonferroni'] else ''}")
    print("busier at weekend:", [(x["camera"], x["ratio"]) for x in K["busier_on_weekend"]])


if __name__ == "__main__":
    main()
