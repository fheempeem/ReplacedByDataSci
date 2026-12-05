"""Do cameras near a school have a stronger morning peak?   python src/school_morning.py

Hypothesis written BEFORE looking at the 500 m result (docs/school_morning.md):
  H1  on weekdays the morning share of traffic (07-09 vs the whole day 07-18) is HIGHER for cameras with >= 1 school within 500 m.
Outcome   morning share = mean vehicles per image at 07-09 / mean vehicles per image at 07-18 (per camera, weekdays, daytime).
Exposure  near_school = >= 1 OSM school within 500 m (300 m, >= 2 schools and the school count are sensitivity checks).
Controls  distance to the city centre and the camera's overall traffic level (log vehicles per image).
Inference 95% intervals by resampling SITES (cameras closer than 100 m count as one site: they see the same places).
Left out  camera 1362 (position could not be verified); 27 Aug (no usable images 06:00-08:59); camera-hours with < 3 images;
          anything after dusk. Writes docs/school/*.png and docs/school/school_numbers.json.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import EXPORT_DIR, ROOT, open_catalog

OUT = ROOT / "docs" / "school"
EXCLUDE_CAMERAS = {"1362"}
EXCLUDE_DAYS = {"2026-08-27"}
MIN_IMAGES = 3
CENTRE = (13.7567, 100.5018)  # Democracy Monument
MORNING, ALLDAY = [7, 8, 9], list(range(7, 19))
BLUE, ORANGE, GREY, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#c8493b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100})
RNG = np.random.default_rng(11)


def metres(lat1, lng1, lat2, lng2):
    return np.sqrt(((lat1 - lat2) * 111000) ** 2 + ((lng1 - lng2) * 108000) ** 2)


def sites(cp: pd.DataFrame, radius: float = 100) -> pd.Series:
    """Connected groups of cameras closer than `radius` metres (they share their surroundings)."""
    ids = list(cp["camera_id"])
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows = list(cp.itertuples())
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if metres(a.lat, a.lng, b.lat, b.lng) < radius:
                parent[find(a.camera_id)] = find(b.camera_id)
    return pd.Series({i: find(i) for i in ids})


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    h = pd.read_parquet(EXPORT_DIR / "camera_hourly.parquet")
    cp = pd.read_parquet(EXPORT_DIR / "camera_profile.parquet")
    cp = cp[~cp["camera_id"].isin(EXCLUDE_CAMERAS)].dropna(subset=["lat", "lng"]).reset_index(drop=True)
    poi = open_catalog().connection.sql("SELECT lat, lng FROM bkk.bronze.osm_poi WHERE category = 'school'").df()
    for r in (300, 500):
        cp[f"schools_{r}"] = [int((metres(c.lat, c.lng, poi.lat.to_numpy(), poi.lng.to_numpy()) <= r).sum()) for c in cp.itertuples()]
    cp["dist_centre_km"] = metres(cp["lat"], cp["lng"], CENTRE[0], CENTRE[1]) / 1000
    cp["site"] = sites(cp).to_numpy()
    d = h[(h["light_group"] == "day") & (~h["is_weekend"]) & (h["n_images"] >= MIN_IMAGES) & (~h["service_date"].isin(EXCLUDE_DAYS))
          & (h["camera_id"].isin(cp["camera_id"])) & (h["hour_of_day"].isin(ALLDAY))]
    return d, cp


def outcome(d: pd.DataFrame, cp: pd.DataFrame) -> pd.DataFrame:
    prof = d.groupby(["camera_id", "hour_of_day"])["avg_vehicles"].mean().unstack().reindex(columns=ALLDAY)
    ok = prof.notna().sum(axis=1) >= 10  # a camera needs most of the 12 daytime hours
    prof = prof[ok]
    t = cp.set_index("camera_id").loc[prof.index].copy()
    t["morning_share"] = prof[MORNING].mean(axis=1) / prof.mean(axis=1)
    t["midday_share"] = prof[[11, 12, 13]].mean(axis=1) / prof.mean(axis=1)  # control outcome: no school mechanism expected
    t["log_level"] = np.log(prof.mean(axis=1))
    t.attrs["profile"] = prof.div(prof.mean(axis=1), axis=0)
    return t


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0]


def site_boot(t: pd.DataFrame, fn, n: int = 3000) -> tuple[float, tuple[float, float]]:
    """Point estimate and 95% interval, resampling whole sites."""
    groups = {s: g.index for s, g in t.groupby("site")}
    keys = list(groups)
    est = fn(t)
    vals = []
    for _ in range(n):
        pick = RNG.choice(len(keys), len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        vals.append(fn(t.loc[idx]))
    return float(est), tuple(float(x) for x in np.nanpercentile(vals, [2.5, 97.5]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, cp = build()
    t = outcome(d, cp)
    # the same camera can appear many times in a bootstrap sample: give every draw a fresh integer index through site_boot
    t = t.reset_index().rename(columns={"index": "camera_id"})
    t["near"] = t["schools_500"] >= 1
    K: dict = {"n_cameras": int(len(t)), "n_sites": int(t["site"].nunique()), "weekdays_used": sorted(set(d["service_date"].unique())),
               "n_near_500": int(t["near"].sum()), "n_far_500": int((~t["near"]).sum()), "n_near_300": int((t["schools_300"] >= 1).sum()),
               "n_ge2_500": int((t["schools_500"] >= 2).sum())}

    def diff(col, flag):
        return lambda s: s.loc[flag(s), col].mean() - s.loc[~flag(s), col].mean()

    res = {}
    for name, flag in [("500 m, >= 1 school (primary)", lambda s: s["schools_500"] >= 1), ("300 m, >= 1 school", lambda s: s["schools_300"] >= 1),
                       ("500 m, >= 2 schools", lambda s: s["schools_500"] >= 2)]:
        for col in ("morning_share", "midday_share"):
            e, ci = site_boot(t, diff(col, flag))
            res[f"{name} | {col}"] = {"difference": e, "ci": ci, "mean_near": float(t.loc[flag(t), col].mean()), "mean_far": float(t.loc[~flag(t), col].mean())}
    K["group_differences"] = res

    def adj(s):  # coefficient of near_school after the controls
        b = ols(s["morning_share"].to_numpy(), np.column_stack([(s["schools_500"] >= 1).astype(float), s["dist_centre_km"], s["log_level"]]))
        return b[1]

    e, ci = site_boot(t, adj)
    K["adjusted_near_school_effect_morning_share"] = {"coef": e, "ci": ci}
    # the continuous version: one more school within 500 m
    def per_school(s):
        b = ols(s["morning_share"].to_numpy(), np.column_stack([s["schools_500"], s["dist_centre_km"], s["log_level"]]))
        return b[1]

    e2, ci2 = site_boot(t, per_school)
    K["adjusted_per_extra_school"] = {"coef": e2, "ci": ci2}
    K["corr_schools_with_distance_to_centre"] = float(t[["schools_500", "dist_centre_km"]].corr("spearman").iloc[0, 1])
    K["morning_share_sd"] = float(t["morning_share"].std())

    # figure: normalised profiles, near vs far
    P = d.groupby(["camera_id", "hour_of_day"])["avg_vehicles"].mean().unstack().reindex(columns=ALLDAY)
    P = P.div(P.mean(axis=1), axis=0).loc[t["camera_id"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for lab, m, col in [(f"school within 500 m ({int(t['near'].sum())} cameras)", t["near"].to_numpy(), BLUE), (f"no school ({int((~t['near']).sum())})", ~t["near"].to_numpy(), ORANGE)]:
        g = P[m]
        mean = g.mean()
        boots = [g.sample(len(g), replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(500)]
        lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
        a.fill_between(ALLDAY, lo, hi, color=col, alpha=0.15)
        a.plot(ALLDAY, mean, color=col, marker="o", label=lab)
    a.axvspan(6.5, 9.5, color=GREY, alpha=0.12)
    a.set(xlabel="hour of day (weekdays)", ylabel="vehicles relative to the camera's own daytime mean", title="Hourly profile: near a school vs not", xticks=ALLDAY)
    a.legend(frameon=False, fontsize=8)
    keys = list(res)
    names = ["500 m, >= 1", "300 m, >= 1", "500 m, >= 2"]
    for i, (n, k) in enumerate(zip(names, ["500 m, >= 1 school (primary)", "300 m, >= 1 school", "500 m, >= 2 schools"])):
        for j, (col, color, off) in enumerate([("morning_share", BLUE, 0.12), ("midday_share", GREY, -0.12)]):
            r = res[f"{k} | {col}"]
            b.errorbar(r["difference"], i + off, xerr=[[r["difference"] - r["ci"][0]], [r["ci"][1] - r["difference"]]], fmt="o", color=color,
                       label=("morning 07-09 (hypothesis)" if col == "morning_share" else "midday 11-13 (control)") if i == 0 else None)
    r = K["adjusted_near_school_effect_morning_share"]
    b.errorbar(r["coef"], 3, xerr=[[r["coef"] - r["ci"][0]], [r["ci"][1] - r["coef"]]], fmt="s", color=RED, label="morning, adjusted for centre distance and traffic level")
    b.axvline(0, color="black", lw=0.8)
    b.set_yticks(range(4))
    b.set_yticklabels(names + ["500 m, adjusted"])
    b.invert_yaxis()
    b.set(xlabel="difference in morning share, near minus far (0 = no difference)", title="Near-school minus far, with 95% intervals (by site)")
    b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "school_morning.png", dpi=150)
    plt.close(fig)
    (OUT / "school_numbers.json").write_text(json.dumps(K, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(K, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
