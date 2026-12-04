"""EDA part 2: data problems found by looking at the raw material.   python src/eda_issues.py

Charts 16-21 go to docs/eda/ (pushable). Example photos go to docs/eda/photos/ (ignored by git, they are public CCTV frames).
Numbers go to docs/eda/issue_numbers.json. The write-up is docs/eda.md.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import EXPORT_DIR, RAW_DIR, ROOT, open_catalog

OUT = ROOT / "docs" / "eda"
PHOTOS = OUT / "photos"
BLUE, ORANGE, GREY, GREEN, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#3a9d6e", "#c8493b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 11})
KEY: dict = {}
con = open_catalog().connection


def q(sql: str) -> pd.DataFrame:
    return con.sql(sql).df()


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print("  saved", name)


# ------------------------------------------------------------------------------------------------ charts
def chart_16() -> None:
    u = q("""SELECT strftime(b.captured_at, '%m-%d') d, CAST(strftime(b.captured_at, '%H') AS INT) h, COUNT(*) n
             FROM bkk.bronze.cctv_images b JOIN bkk.silver.image_features f USING (image_id) JOIN bkk.silver.image_scan s USING (image_id)
             WHERE NOT f.is_frozen AND s.reason IS NULL GROUP BY 1, 2""")
    g = u.pivot(index="h", columns="d", values="n").fillna(0)
    g = g.loc[6:20]
    pct = g / 600 * 100  # 100 cameras x 6 images an hour
    fig, ax = plt.subplots(figsize=(8.5, 5))
    im = ax.imshow(pct.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100, origin="lower")
    ax.set(title="Usable images as % of the 600 expected per hour", xticks=range(len(pct.columns)), yticks=range(len(pct.index)))
    ax.set_xticklabels(pct.columns)
    ax.set_yticklabels([f"{h:02d}" for h in pct.index])
    ax.grid(False)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            if v < 97:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="% usable")
    save(fig, "16_usable_images_hour_day")
    KEY["usable_pct_morning"] = {c: [round(float(pct.loc[h, c]), 0) for h in (6, 7, 8)] for c in pct.columns}
    rest = pct.loc[9:20].values
    KEY["usable_pct_9_to_20_mean"] = round(float(rest.mean()), 1)
    KEY["usable_pct_9_to_20_min"] = round(float(rest.min()), 1)


def chart_17() -> None:
    kinds = {
        "blank white frame": "SELECT image_id FROM bkk.silver.rejected_images",
        "colour-bar test card": "SELECT image_id FROM bkk.silver.image_scan WHERE reason = 'test_card'",
        "grey / green glitch": "SELECT image_id FROM bkk.silver.image_scan WHERE reason IN ('glitch_gray', 'glitch_green')",
        "unreadable (blurred)": "SELECT image_id FROM bkk.silver.image_scan WHERE reason = 'unreadable'",
    }
    colors = [GREY, ORANGE, RED, BLUE]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bottom = np.zeros(16)
    hours = np.arange(6, 22)
    counts = {}
    for (name, sql), color in zip(kinds.items(), colors):
        t = q(f"SELECT CAST(strftime(b.captured_at, '%H') AS INT) h, COUNT(*) n FROM bkk.bronze.cctv_images b WHERE image_id IN ({sql}) GROUP BY 1").set_index("h")["n"]
        v = t.reindex(hours).fillna(0).values
        ax[0].bar(hours, v, bottom=bottom, color=color, label=name)
        bottom += v
        counts[name] = int(t.sum())
    ax[0].set(title="Images set aside by hour of day", xlabel="hour", ylabel="images", xticks=hours)
    ax[0].legend(fontsize=8)
    by_cam = q("""SELECT b.camera_id, COUNT(*) n FROM bkk.bronze.cctv_images b
                  WHERE image_id IN (SELECT image_id FROM bkk.silver.image_scan WHERE reason IS NOT NULL) GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")
    ax[1].barh([f"ID {c}" for c in by_cam["camera_id"]], by_cam["n"], color=RED)
    ax[1].invert_yaxis()
    ax[1].set(title="Cameras with the most glitch / unreadable images", xlabel="images")
    save(fig, "17_images_set_aside_when_where")
    KEY["set_aside_counts"] = counts
    KEY["blank_white_by_day"] = q("SELECT strftime(captured_at, '%m-%d') d, COUNT(*) n FROM bkk.silver.rejected_images GROUP BY 1 ORDER BY 1").set_index("d")["n"].to_dict()
    KEY["blank_white_hours"] = q("SELECT CAST(strftime(captured_at, '%H') AS INT) h, COUNT(*) n FROM bkk.silver.rejected_images GROUP BY 1 ORDER BY 1").set_index("h")["n"].to_dict()
    KEY["blank_white_sizes"] = q("SELECT b.file_size_bytes s, COUNT(*) n FROM bkk.silver.rejected_images r JOIN bkk.bronze.cctv_images b USING (image_id) GROUP BY 1 ORDER BY 2 DESC LIMIT 4").set_index("s")["n"].to_dict()
    KEY["unreadable_by_camera"] = q("SELECT b.camera_id, COUNT(*) n FROM bkk.silver.image_scan s JOIN bkk.bronze.cctv_images b USING (image_id) WHERE s.reason = 'unreadable' GROUP BY 1 ORDER BY 2 DESC LIMIT 4").set_index("camera_id")["n"].to_dict()


def chart_18() -> None:
    top = q("SELECT camera_id, COUNT(*) n FROM bkk.silver.image_features WHERE is_frozen GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
    t = q("""SELECT strftime(captured_at, '%Y-%m-%d %H') k, COUNT(DISTINCT camera_id) cams FROM bkk.silver.image_features WHERE is_frozen GROUP BY 1 ORDER BY 1""")
    t["when"] = pd.to_datetime(t["k"], format="%Y-%m-%d %H")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [1, 1.6]})
    ax[0].barh([f"ID {c}" for c in top["camera_id"]], top["n"], color=ORANGE)
    ax[0].invert_yaxis()
    ax[0].set(title="Frozen frames per camera (top 10)", xlabel="frames")
    ax[1].bar(t["when"], t["cams"], width=0.03, color=BLUE)
    ax[1].set(title="Cameras frozen in the same hour", ylabel="cameras")
    ax[1].tick_params(axis="x", rotation=30)
    peak = t.sort_values("cams", ascending=False).head(3)
    for r, off in zip(peak.itertuples(), [(4, 3), (-105, 6), (4, 3)]):
        ax[1].annotate(f"{r.when:%d %b %H:00}: {r.cams}", (r.when, r.cams), fontsize=8, xytext=off, textcoords="offset points")
    save(fig, "18_frozen_cameras")
    KEY["frozen_total"] = int(q("SELECT COUNT(*) n FROM bkk.silver.image_features WHERE is_frozen")["n"].iloc[0])
    KEY["frozen_cameras"] = int(q("SELECT COUNT(DISTINCT camera_id) n FROM bkk.silver.image_features WHERE is_frozen")["n"].iloc[0])
    KEY["frozen_top"] = dict(zip(top["camera_id"], top["n"].astype(int)))
    KEY["frozen_peak_hours"] = {f"{r.when:%m-%d %H}": int(r.cams) for r in peak.itertuples()}
    sync = q("""SELECT camera_id, MIN(strftime(captured_at, '%H:%M')) t0, MAX(strftime(captured_at, '%H:%M')) t1 FROM bkk.silver.image_features
                WHERE is_frozen AND strftime(captured_at, '%Y-%m-%d') = '2026-08-28' AND strftime(captured_at, '%H:%M') BETWEEN '13:05' AND '13:45'
                GROUP BY 1 ORDER BY 2""")
    KEY["freeze_28aug_13h"] = {"cameras": sync["camera_id"].tolist(), "from": sync["t0"].min(), "to": sync["t1"].max()}


def chart_19() -> None:
    n = q("SELECT DISTINCT camera_id, camera_name, view_desc FROM bkk.bronze.cctv_images")
    n["name_len"], n["view_len"] = n["camera_name"].str.len(), n["view_desc"].str.len()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.arange(5, 41)
    ax.hist(n["name_len"], bins=bins, color=BLUE, alpha=0.8, label="camera name (file name)")
    ax.hist(n["view_len"], bins=bins, color=ORANGE, alpha=0.6, label="view description (file name)")
    ax.axvline(26.5, color=RED, ls="--")
    ax.text(29.2, ax.get_ylim()[1] * 0.85, "many names are cut at 27-28 characters", color=RED, fontsize=8)
    ax.set(title="Length of the Thai names in the file names", xlabel="characters", ylabel="cameras")
    ax.legend()
    save(fig, "19_name_lengths")
    unclosed = n.apply(lambda r: any(s.count("(") > s.count(")") for s in (r["camera_name"], r["view_desc"])), axis=1)
    KEY["names_ge_28"] = int((n["name_len"] >= 28).sum())
    KEY["views_ge_28"] = int((n["view_len"] >= 28).sum())
    KEY["names_ge_27"] = int((n["name_len"] >= 27).sum())
    KEY["views_ge_27"] = int((n["view_len"] >= 27).sum())
    KEY["cameras_with_cut_name_or_view"] = int(((n["name_len"] >= 28) | (n["view_len"] >= 28)).sum())
    KEY["cameras_name_or_view_ge_27"] = int(((n["name_len"] >= 27) | (n["view_len"] >= 27)).sum())
    KEY["cameras_with_unclosed_bracket"] = n.loc[unclosed, "camera_id"].tolist()
    KEY["duplicate_names"] = int((n["camera_name"].value_counts() > 1).sum())


def chart_20() -> None:
    cp = pd.read_parquet(EXPORT_DIR / "camera_profile.parquet")
    rows = []
    lat, lng = np.radians(cp["lat"].values), np.radians(cp["lng"].values)
    ids, src = cp["camera_id"].values, cp["coord_source"].values
    for i in range(len(cp)):
        for j in range(i + 1, len(cp)):
            h = np.sin((lat[j] - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lng[j] - lng[i]) / 2) ** 2
            d = 2 * 6371000 * np.arcsin(np.sqrt(h))
            if d < 100:
                rows.append((ids[i], ids[j], d, "BMA page" if src[i] == src[j] == "bma" else "involves a hand-picked / Nominatim point"))
    p = pd.DataFrame(rows, columns=["a", "b", "m", "kind"]).sort_values("m")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh([f"{a} & {b}" for a, b in zip(p["a"], p["b"])], p["m"], color=[BLUE if k == "BMA page" else ORANGE for k in p["kind"]])
    ax.invert_yaxis()
    for i, m in enumerate(p["m"]):
        ax.text(m + 1, i, f"{m:.1f}", va="center", fontsize=8)
    ax.set(title="Camera pairs closer than 100 m", xlabel="distance (m)", xlim=(0, 90))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="both positions from the BMA page"), Patch(color=ORANGE, label="involves a hand-picked / Nominatim point")], fontsize=8, loc="center right")
    save(fig, "20_camera_pairs")
    bma = p[p["kind"] == "BMA page"]
    KEY["pairs_lt_100m_all"] = len(p)
    KEY["pairs_lt_100m_bma_only"] = len(bma)
    KEY["pairs_bma_list"] = [[a, b, round(m, 1)] for a, b, m in zip(bma["a"], bma["b"], bma["m"])]


def chart_21() -> None:
    h = pd.read_parquet(EXPORT_DIR / "camera_hourly.parquet")
    g = h.groupby("service_date").agg(mean_rain=("rain_mm", "mean"), share=("rain_mm", lambda s: (s >= 1).mean() * 100), heavy=("rain_mm", lambda s: int((s > 5).sum())))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar([d[5:] for d in g.index], g["share"], color=BLUE)
    ax[0].set(title="Share of camera-hours with rain >= 1 mm/h", ylabel="%")
    ax[1].bar([d[5:] for d in g.index], g["heavy"], color=RED)
    ax[1].set(title="Camera-hours with rain > 5 mm/h", ylabel="camera-hours")
    save(fig, "21_rain_by_day")
    KEY["rain_share_ge1_by_day"] = g["share"].round(1).to_dict()
    KEY["rain_heavy_by_day"] = g["heavy"].astype(int).to_dict()


# ------------------------------------------------------------------------------------------------ photos
def label(im: Image.Image, text: str) -> Image.Image:
    im = im.convert("RGB")
    canvas = Image.new("RGB", (im.width, im.height + 18), "white")
    canvas.paste(im, (0, 18))
    ImageDraw.Draw(canvas).text((4, 3), text, fill="black")
    return canvas


def sheet(parts: list[Image.Image], name: str, scale: float = 1.6) -> None:
    parts = [p.resize((int(p.width * scale), int(p.height * scale)), Image.LANCZOS) for p in parts]
    w, hgt = sum(p.width for p in parts) + 6 * (len(parts) - 1), max(p.height for p in parts)
    sh = Image.new("RGB", (w, hgt), "white")
    x = 0
    for p in parts:
        sh.paste(p, (x, 0))
        x += p.width + 6
    PHOTOS.mkdir(parents=True, exist_ok=True)
    sh.save(PHOTOS / name, quality=90)
    print("  photo", name)


def frame(camera: str, stamp: str):
    r = q(f"SELECT source_file, strftime(captured_at, '%Y-%m-%d %H:%M:%S') t FROM bkk.bronze.cctv_images WHERE camera_id = '{camera}' AND strftime(captured_at, '%Y-%m-%d %H:%M') >= '{stamp}' ORDER BY captured_at LIMIT 1").iloc[0]
    return Image.open(RAW_DIR / r["source_file"]), r["t"]


def photos() -> None:
    a, ta = frame("150", "2026-08-26 19:41")
    b, tb = frame("150", "2026-08-27 06:06")
    c, tc = frame("150", "2026-08-27 20:56")
    sheet([label(a, f"cam 150, file time {ta}"), label(b, f"cam 150, file time {tb}"), label(c, f"cam 150, file time {tc}")], "cam150_frozen.jpg")
    a, ta = frame("529", "2026-08-30 15:55")
    b, tb = frame("529", "2026-08-30 16:05")
    c, tc = frame("529", "2026-08-30 16:25")
    sheet([label(a, f"cam 529, {ta}"), label(b, f"cam 529, {tb} (set aside as unreadable)"), label(c, f"cam 529, {tc}")], "cam529_rain.jpg")
    parts = []
    for reason, cam, title in [("test_card", "432", "colour-bar test card, cam 432"), ("glitch_gray", "169", "grey glitch, cam 169"), ("glitch_green", "32", "green glitch, cam 32")]:
        r = q(f"SELECT b.source_file FROM bkk.silver.image_scan s JOIN bkk.bronze.cctv_images b USING (image_id) WHERE s.reason = '{reason}' AND b.camera_id = '{cam}' ORDER BY b.captured_at LIMIT 1")
        parts.append(label(Image.open(RAW_DIR / r["source_file"].iloc[0]), title))
    r = q("SELECT b.source_file, b.file_size_bytes s FROM bkk.silver.rejected_images x JOIN bkk.bronze.cctv_images b USING (image_id) ORDER BY b.captured_at LIMIT 1")
    parts.append(label(Image.open(RAW_DIR / r["source_file"].iloc[0]), f"blank white frame ({int(r['s'].iloc[0])} bytes)"))
    sheet(parts, "image_problems.jpg", scale=1.0)
    r = q("""SELECT b.source_file FROM bkk.bronze.cctv_images b JOIN bkk.silver.image_scan s USING (image_id)
             WHERE b.camera_id = '370' AND s.reason = 'unreadable' ORDER BY b.captured_at LIMIT 1""")
    r2 = q("""SELECT b.source_file FROM bkk.bronze.cctv_images b JOIN bkk.silver.image_scan s USING (image_id)
              WHERE b.camera_id = '370' AND s.reason IS NULL AND strftime(b.captured_at, '%H') = '12' ORDER BY b.captured_at LIMIT 1""")
    sheet([label(Image.open(RAW_DIR / r2["source_file"].iloc[0]), "cam 370, a usable frame"), label(Image.open(RAW_DIR / r["source_file"].iloc[0]), "cam 370, set aside as unreadable")], "cam370_unreadable.jpg")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chart_16(); chart_17(); chart_18(); chart_19(); chart_20(); chart_21()
    photos()
    (OUT / "issue_numbers.json").write_text(json.dumps(KEY, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
