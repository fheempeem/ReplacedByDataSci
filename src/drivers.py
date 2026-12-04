"""What drives traffic?  Variance decomposition of daytime camera-hours (pure pandas/numpy, used by the dashboard).

Question: of all the variation in how busy a camera-hour is, how much comes from WHERE (which camera), WHEN (hour, weekday vs
weekend, each camera's own daily rhythm), WEATHER (rain, image wetness, PM2.5, temperature, humidity) and WHICH DAY (anything
else that differed between days)?  This describes the week we have; it does not forecast, so it does not need many weeks.

1. sequential     add the factors one at a time (where -> when -> weather -> day); R^2 gained per step, plus each factor alone
2. shapley        order-free share of R^2 per factor: the average gain over every order of adding the factors
3. bootstrap      95% intervals for (1) and (2) by resampling cameras
4. permutation    is the weather / day share larger than chance? weather is shuffled between whole days (same camera, same hour)
5. by_class       the same decomposition for cars, motorcycles, buses and trucks separately (+ class_by_hour: the mix by hour)
6. per_camera     for each camera: how regular it is (share explained by its own hour x day-type pattern, adjusted R^2)

Daytime rows only (light_group == 'day'): after dusk YOLO under-counts, so day and dark rows are not comparable.
Fitting: ordinary least squares. When the camera x hour cell is in the model it is absorbed by demeaning within cells
(Frisch-Waugh-Lovell), which gives the same R^2 as ~1,300 dummy columns, quickly.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "data" / "export"

WX = ["rain_mm", "wet_score", "pm2_5", "temperature_c", "humidity_pct"]
FACTORS = [  # key, label, group (where / when / weather / day)
    ("camera", "Which camera", "Where"),
    ("hour", "Hour of day", "When"),
    ("daytype", "Weekday vs weekend", "When"),
    ("rhythm", "Each camera's own daily rhythm", "When"),
    ("weather", "Weather (rain, wetness, PM2.5, temp., humidity)", "Weather"),
    ("day", "Which day (anything else day-specific)", "Day"),
]
KEYS = [f[0] for f in FACTORS]
LABEL = {k: l for k, l, _ in FACTORS}
GROUP = {k: g for k, _, g in FACTORS}
TARGETS = {"avg_vehicles": "Vehicles per image", "congestion_index": "Congestion index"}
CLASSES = {"avg_car": "Cars", "avg_motorcycle": "Motorcycles", "avg_bus": "Buses", "avg_truck": "Trucks"}


# ------------------------------------------------------------------ data + design
def day_rows(hourly: pd.DataFrame) -> pd.DataFrame:
    d = hourly[hourly["light_group"] == "day"].dropna(subset=["congestion_index"]).copy()
    for c in WX:
        d[c] = d[c].astype(float).fillna(d[c].mean())
    d["is_weekend"] = d["is_weekend"].astype(int)
    return d.reset_index(drop=True)


def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s, sort=True)[0]


class Design:
    """Holds every factor's columns for one set of rows, and fits OLS on any subset of factors."""

    def __init__(self, d: pd.DataFrame, cam_col: str = "camera_id"):
        self.n = len(d)
        cam = _codes(d[cam_col])
        hour = _codes(d["hour_of_day"])
        self.cell = cam * 100 + hour                       # camera x hour cell (absorbed when 'rhythm' is in)
        self.cell = _codes(pd.Series(self.cell))
        self.ncell = int(self.cell.max()) + 1
        self.cols = {
            "camera": _dummies(cam),
            "hour": _dummies(hour),
            "daytype": d[["is_weekend"]].to_numpy(float),
            "weather": _z(d[WX].to_numpy(float)),
            "day": _dummies(_codes(d["service_date"])),
        }

    def _demean(self, a: np.ndarray) -> np.ndarray:
        a = a.reshape(self.n, -1)
        sums = np.zeros((self.ncell, a.shape[1]))
        np.add.at(sums, self.cell, a)
        cnt = np.bincount(self.cell, minlength=self.ncell)[:, None]
        return a - (sums / cnt)[self.cell]

    def r2(self, y: np.ndarray, keys, weather: np.ndarray | None = None) -> float:
        keys = set(keys)
        sst = float(((y - y.mean()) ** 2).sum())
        if not keys:
            return 0.0
        absorb = "rhythm" in keys
        if absorb:  # camera x hour cells span camera, hour and the intercept
            keys -= {"rhythm", "camera", "hour"}
        cols = [weather if (k == "weather" and weather is not None) else self.cols[k] for k in sorted(keys)]
        if absorb:
            yt = self._demean(y).ravel()
            if not cols:
                return 1 - float((yt ** 2).sum()) / sst
            X = self._demean(np.hstack(cols))
        else:
            yt = y - y.mean()
            X = np.hstack(cols)
            X = X - X.mean(axis=0)
        b, *_ = np.linalg.lstsq(X, yt, rcond=None)
        return 1 - float(((yt - X @ b) ** 2).sum()) / sst


def _dummies(codes: np.ndarray) -> np.ndarray:
    k = int(codes.max()) + 1
    m = np.zeros((len(codes), k - 1))
    rows = np.nonzero(codes > 0)[0]
    m[rows, codes[rows] - 1] = 1.0
    return m


def _z(a: np.ndarray) -> np.ndarray:
    sd = a.std(axis=0)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1)


# ------------------------------------------------------------------ 1 + 2. sequential and Shapley
def _sequential(D: Design, y: np.ndarray) -> dict[str, float]:
    out, prev = {}, 0.0
    for i, k in enumerate(KEYS):
        r = D.r2(y, KEYS[: i + 1])
        out[k] = r - prev
        prev = r
    return out


def _shapley(D: Design, y: np.ndarray) -> dict[str, float]:
    n = len(KEYS)
    cache: dict[frozenset, float] = {}

    def r2(s):
        s = frozenset(s)
        # hierarchy: a camera-specific rhythm (camera x hour interaction) only counts once camera AND hour are in;
        # otherwise the rhythm cells would also carry the camera level and the hour effect, and take their credit
        if "rhythm" in s and not {"camera", "hour"} <= s:
            s = s - {"rhythm"}
        if s not in cache:
            cache[s] = D.r2(y, s)
        return cache[s]

    out = {}
    for k in KEYS:
        rest = [x for x in KEYS if x != k]
        tot = 0.0
        for m in range(n):
            w = math.factorial(m) * math.factorial(n - m - 1) / math.factorial(n)
            for s in itertools.combinations(rest, m):
                tot += w * (r2(s + (k,)) - r2(s))
        out[k] = tot
    return out


def decomposition(d: pd.DataFrame, targets: dict[str, str]) -> pd.DataFrame:
    D = Design(d)
    rows = []
    for col, name in targets.items():
        y = d[col].to_numpy(float)
        seq, sh = _sequential(D, y), _shapley(D, y)
        full = D.r2(y, KEYS)
        for k in KEYS:
            # 'alone' for the rhythm is undefined (it cannot exist without camera and hour), so it is left empty
            alone = np.nan if k == "rhythm" else D.r2(y, [k])
            rows.append({"target": name, "target_col": col, "factor": LABEL[k], "key": k, "group": GROUP[k],
                         "sequential": seq[k], "shapley": sh[k], "alone": alone, "full_r2": full, "n": D.n})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. bootstrap over cameras
def bootstrap(d: pd.DataFrame, n_boot: int = 100, seed: int = 7) -> pd.DataFrame:
    """Resample cameras with replacement (a camera drawn twice counts as two cameras); 95% percentile intervals."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in d.groupby("camera_id")}
    ids = np.array(sorted(groups))
    draws = []
    for b in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        bd = pd.concat([groups[c].assign(_cam=i) for i, c in enumerate(pick)], ignore_index=True)
        D = Design(bd, cam_col="_cam")
        for col, name in TARGETS.items():
            y = bd[col].to_numpy(float)
            seq, sh = _sequential(D, y), _shapley(D, y)
            for k in KEYS:
                draws.append({"target": name, "key": k, "b": b, "sequential": seq[k], "shapley": sh[k]})
    s = pd.DataFrame(draws)
    q = s.groupby(["target", "key"]).agg(
        sequential_lo=("sequential", lambda x: x.quantile(0.025)), sequential_hi=("sequential", lambda x: x.quantile(0.975)),
        shapley_lo=("shapley", lambda x: x.quantile(0.025)), shapley_hi=("shapley", lambda x: x.quantile(0.975)),
    ).reset_index()
    q["n_boot"] = n_boot
    return q


# ------------------------------------------------------------------ 4. permutation test (weather, day)
def permutation_test(d: pd.DataFrame, n_perm: int = 300, seed: int = 11) -> pd.DataFrame:
    """Is the weather share more than chance?

    Statistic: R^2 gained by weather on top of camera, hour, day type and each camera's rhythm (the sequential step).
    Null: give every row the weather of a DIFFERENT day (same camera, same hour), with the 7 days shuffled as whole days, so
    the shuffled weather keeps its real hour-to-hour and camera-to-camera structure but loses any link with that day's traffic.
    """
    rng = np.random.default_rng(seed)
    D = Design(d)
    base_keys = ["camera", "hour", "daytype", "rhythm"]
    days = sorted(d["service_date"].unique())
    wx = d.set_index(["camera_id", "hour_of_day", "service_date"])[WX]
    wx = wx[~wx.index.duplicated()]
    real = D.cols["weather"]
    mean_wx = d[WX].mean().to_numpy()
    sd_wx = d[WX].std(ddof=0).replace(0, 1).to_numpy()
    rows = []
    for col, name in TARGETS.items():
        y = d[col].to_numpy(float)
        base = D.r2(y, base_keys)
        obs = D.r2(y, base_keys + ["weather"], weather=real) - base
        null = []
        for _ in range(n_perm):
            perm = dict(zip(days, rng.permutation(days)))
            idx = pd.MultiIndex.from_arrays([d["camera_id"], d["hour_of_day"], d["service_date"].map(perm)])
            w = wx.reindex(idx).to_numpy(float)
            w = np.where(np.isnan(w), mean_wx, w)
            null.append(D.r2(y, base_keys + ["weather"], weather=(w - mean_wx) / sd_wx) - base)
        null = np.array(null)
        rows.append({"target": name, "observed": obs, "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
                     "p_value": float((1 + (null >= obs).sum()) / (1 + n_perm)), "n_perm": n_perm})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 6. per camera regularity
def _weather_gain(y: np.ndarray, cell: np.ndarray, k: int, W: np.ndarray, sst: float) -> float:
    """Share of variance the weather explains on top of the camera's own hour x day-type means."""
    cnt = np.bincount(cell, minlength=k)
    resid = y - (np.bincount(cell, weights=y, minlength=k) / cnt)[cell]
    sums = np.zeros((k, W.shape[1]))
    np.add.at(sums, cell, W)
    Wd = W - (sums / cnt[:, None])[cell]
    b, *_ = np.linalg.lstsq(Wd, resid, rcond=None)
    return float(((resid ** 2).sum() - ((resid - Wd @ b) ** 2).sum()) / sst)


def per_camera(d: pd.DataFrame, n_perm: int = 200, seed: int = 5) -> pd.DataFrame:
    """How regular is each camera? Share of its own hour-to-hour and day-to-day variation explained by its hour x day-type
    pattern (adjusted R^2, which removes the fit that ~26 cell means get from noise alone), and what the weather adds.

    weather_p: day-shuffle permutation p-value, as in permutation_test (the camera keeps its weather at the same hour, taken
    from another day). An ordinary F-test is NOT used: hours of the same day are not independent, and slow-moving weather
    (temperature, humidity, PM2.5) then picks up whatever else made that day different, which the F-test reads as signal.
    """
    rng = np.random.default_rng(seed)
    days = sorted(d["service_date"].unique())
    day_ix = {x: i for i, x in enumerate(days)}
    perm_ix = [rng.permutation(len(days)) for _ in range(n_perm)]  # day i takes the weather of day perm[i]
    wx_all = d.set_index(["camera_id", "hour_of_day", "service_date"])[WX]
    wx_all = wx_all[~wx_all.index.duplicated()]
    mu, sd = d[WX].mean().to_numpy(), d[WX].std(ddof=0).replace(0, 1).to_numpy()
    rows = []
    for cam, g in d.groupby("camera_id"):
        y = g["congestion_index"].to_numpy(float)
        if len(g) < 40 or y.std() == 0:
            continue
        cell = _codes(g["hour_of_day"].astype(str) + "_" + g["is_weekend"].astype(str))
        k = int(cell.max()) + 1
        means = np.bincount(cell, weights=y, minlength=k) / np.bincount(cell, minlength=k)
        resid = y - means[cell]
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - float((resid ** 2).sum()) / sst
        adj = 1 - (1 - r2) * (len(y) - 1) / max(len(y) - k, 1)
        r2_wx = _weather_gain(y, cell, k, (g[WX].to_numpy(float) - mu) / sd, sst)
        # weather of this camera as a dense [hour, day, variable] array (hours with no images: city mean)
        grid = np.broadcast_to(mu, (24, len(days), len(WX))).copy()
        wc = wx_all.loc[cam].reset_index()
        grid[wc["hour_of_day"].to_numpy(), wc["service_date"].map(day_ix).to_numpy()] = wc[WX].to_numpy(float)
        h_i, d_i = g["hour_of_day"].to_numpy(), g["service_date"].map(day_ix).to_numpy()
        null = [_weather_gain(y, cell, k, (grid[h_i, p[d_i]] - mu) / sd, sst) for p in perm_ix]
        null = np.array(null)
        df2 = max(len(y) - k - len(WX), 1)
        f_stat = (r2_wx / len(WX)) / max((1 - r2 - r2_wx) / df2, 1e-12)
        rows.append({"camera_id": cam, "n_hours": len(g), "regularity_adj_r2": adj, "regularity_r2": r2,
                     "weather_adds": r2_wx, "weather_adds_null_mean": float(null.mean()),
                     "weather_p": float((1 + (null >= r2_wx).sum()) / (1 + n_perm)),
                     "weather_p_ftest": float(f_dist.sf(f_stat, len(WX), df2)),  # kept to show why it misleads
                     "mean_vehicles": float(g["avg_vehicles"].mean()),
                     "mean_ci": float(y.mean()), "lat": g["lat"].iloc[0], "lng": g["lng"].iloc[0]})
    return pd.DataFrame(rows).sort_values("regularity_adj_r2")


# ------------------------------------------------------------------ 5b. vehicle mix by hour
def class_by_hour(d: pd.DataFrame) -> pd.DataFrame:
    """Each vehicle type's count per image by hour and day type, relative to its own daytime mean (1.0 = typical),
    plus its share of all vehicles. Shows which types follow the clock most (e.g. trucks vs cars)."""
    cols = list(CLASSES)
    g = d.groupby(["is_weekend", "hour_of_day"])[cols + ["avg_vehicles"]].mean()
    g["n_camera_hours"] = d.groupby(["is_weekend", "hour_of_day"]).size()
    out = []
    for c, name in CLASSES.items():
        t = g[[c, "avg_vehicles", "n_camera_hours"]].reset_index()
        t["relative"] = t[c] / t.groupby("is_weekend")[c].transform("mean")
        t["share"] = t[c] / t["avg_vehicles"]
        out.append(t.rename(columns={c: "per_image"}).assign(vehicle=name))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ run / save / load
def run_all(hourly: pd.DataFrame, n_boot: int = 100, n_perm: int = 300) -> dict:
    d = day_rows(hourly)
    main = decomposition(d, TARGETS)
    ci = bootstrap(d, n_boot=n_boot)
    main = main.merge(ci, on=["target", "key"], how="left")
    return {"main": main, "by_class": decomposition(d, CLASSES), "class_hour": class_by_hour(d),
            "perm": permutation_test(d, n_perm=n_perm), "cameras": per_camera(d)}


FILES = {"main": "drivers_decomposition", "by_class": "drivers_by_class", "class_hour": "drivers_class_by_hour",
         "perm": "drivers_permutation", "cameras": "drivers_per_camera"}


def save(r: dict, out: Path = EXPORT) -> list[Path]:
    paths = []
    for key, stem in FILES.items():
        p = out / f"{stem}.parquet"
        r[key].to_parquet(p, index=False)
        paths.append(p)
    return paths


def load(src: Path = EXPORT) -> dict | None:
    """Saved results, or None if any file is missing or older than camera_hourly.parquet (then recompute)."""
    files = {k: src / f"{stem}.parquet" for k, stem in FILES.items()}
    if not all(p.exists() for p in files.values()):
        return None
    hourly_file = src / "camera_hourly.parquet"
    if hourly_file.exists() and min(p.stat().st_mtime for p in files.values()) < hourly_file.stat().st_mtime:
        return None
    return {k: pd.read_parquet(p) for k, p in files.items()}


if __name__ == "__main__":  # pipeline stage `drivers`
    import sys
    import time

    if "--force" not in sys.argv and load() is not None:
        print("drivers_* exports are newer than camera_hourly.parquet: nothing to do (use --force to recompute)")
        sys.exit(0)
    pd.set_option("display.width", 220)
    t = time.time()
    r = run_all(pd.read_parquet(EXPORT / "camera_hourly.parquet"))
    for p in save(r):
        print("wrote", p.relative_to(ROOT))
    m = r["main"]
    print(m[["target", "factor", "sequential", "sequential_lo", "sequential_hi", "shapley", "shapley_lo", "shapley_hi",
             "alone"]].round(4).to_string(index=False))
    print("\nfull R2:", m.groupby("target")["full_r2"].first().round(3).to_dict())
    print("\n", r["perm"].round(5).to_string(index=False))
    print("\n", r["by_class"].pivot(index="factor", columns="target", values="shapley").round(3).to_string())
    c = r["cameras"]
    print("\nper camera regularity (adj R2): median %.2f, IQR %.2f-%.2f; weather adds median %.3f (shuffled-day median %.3f)" % (
        c["regularity_adj_r2"].median(), *c["regularity_adj_r2"].quantile([0.25, 0.75]), c["weather_adds"].median(),
        c["weather_adds_null_mean"].median()))
    print("cameras where weather is significant at p<0.05: day-shuffle %d, naive F-test %d, of %d (about %.0f expected by chance)" % (
        (c["weather_p"] < 0.05).sum(), (c["weather_p_ftest"] < 0.05).sum(), len(c), 0.05 * len(c)))
    print(c.head(5).round(3).to_string(index=False))
    print(f"\n{time.time() - t:.1f} s")
