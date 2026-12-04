# Bangkok CCTV traffic analysis (2110403 DSDE-CEDT 2026/1 project)

Turns 61,319 raw BMA CCTV images (100 cameras, 25–31 Aug 2026) into a tested lakehouse and a dashboard of traffic
patterns, with rain, PM2.5 and places (OpenStreetMap) as extra sources.

```
raw JPEGs ─► bronze ─► silver ─► gold ─► parquet export ─► Streamlit dashboard
              (what arrived)  (checked + YOLO + light)  (camera x hour)
public web ─► bronze (cameras, weather, PM2.5, OSM)
```

## Run it

Needs [uv](https://docs.astral.sh/uv/) and (for the YOLO step) an NVIDIA GPU; CPU works but takes ~1–2 hours.

```powershell
uv sync
$env:CCTV_RAW_DIR = "C:\path\to\cctv_images\cctv_images"   # folder holding the camera sub-folders
uv run python run_pipeline.py            # all stages; safe to re-run, finished work is skipped
uv run streamlit run src/app.py          # dashboard
```

Useful variants: `--list`, `--dry-run`, `--from gold`, `--only gold,export`, `--skip yolo`.
Each run writes a JSON report to `data/logs/`. The last stage (`validate`) must report 17/17 checks.

## Stages

| stage | script | layer | what it does |
|---|---|---|---|
| bronze | `src/bronze.py` | bronze | register every image: camera, capture time (from file name), size, SHA-256 |
| quality | `src/silver_quality.py` | silver | reject blank/unreadable images (505); flag frozen frames (585) |
| light | `src/silver_light.py` | silver | day / twilight / night from solar elevation |
| problems | `src/silver_problems.py` | silver | find unusable images (33 colour-bar test cards, 16 green glitches, 31 grey glitches, 55 unreadable) -> `silver.image_scan`; excluded from YOLO, gold and the labelling kits |
| yolo | `src/silver_detect.py` | silver | YOLOv8m vehicle counts (car, motorcycle, bus, truck) |
| embed | `src/silver_embed.py` | silver | CLIP image embeddings (needs a GPU for speed; downloads ~600 MB model once) |
| wetness | `src/silver_wetness.py` | silver | wet-road / rain score per image (CLIP zero-shot), daytime use only |
| cameras | `src/scrape_cameras.py` | bronze | camera coordinates: BMA page, OSM Nominatim fallback |
| weather_air | `src/scrape_environment.py` | bronze | hourly rain + PM2.5, Open-Meteo, 3×3 grid |
| osm | `src/scrape_osm.py` | bronze | schools, malls, stations, bus stops… via Overpass |
| gold | `src/gold.py` | gold | camera × hour table, camera profile, audit (full rebuild) |
| export | `src/export_gold.py` | serve | parquet files for the dashboard |
| drivers | `src/drivers.py` | serve | what drives traffic: variance decomposition -> `data/export/drivers_*.parquet` (~7 min CPU; skipped when up to date, `--force` to redo) |
| validate | `src/validate.py` | check | 17 cross-stage consistency checks |

Analysis used by the dashboard lives in `src/analysis.py` (K-Means, rain/PM2.5 effect with camera × hour fixed
effects and bootstrap intervals, anomaly z-scores) and `src/drivers.py` (what drives traffic, dashboard tab ④,
write-up in Thai: `docs/drivers.md`).

## What drives traffic? (`src/drivers.py`)

Splits the variation of daytime camera-hours (vehicles per image) between factors. Shapley shares (order-free), 95% intervals
from resampling cameras:

| where | when (hour, weekday/weekend, camera's rhythm) | weather (rain, wetness, PM2.5, temp., humidity) | which day | not explained |
|---|---|---|---|---|
| **71%** (64–75) | 10% | **0.9%** (0.6–2.0) | 1.8% | 17% |

* Weather explains no more than weather taken from a shuffled day (permutation test, p = 0.79).
* Hour of day matters most for trucks: 14% of vehicles at 10:00–15:00 on weekdays vs 9–11% in the rush hours.
* Per camera regularity (adjusted R² of its hour × day-type pattern): median 0.48; the least regular cameras are listed.
  Per-camera weather tests use day shuffles: a naive F-test flags 22 cameras, the day-shuffle test 12 (about 5 by chance), and
  these are leads, not findings.

## Exploratory data analysis

`docs/eda.md` (Thai text, English charts in `docs/eda/`): how complete the data is, image problems (the 27 Aug morning outage, blank frames at
07:00-08:59, camera 150 frozen for ~25 h), traffic patterns, rain/PM2.5/places, camera positions and names. Rebuild the charts with
`uv run python src/eda.py`, `src/eda_issues.py` and (optional photo gallery, stays in `data/`) `src/eda_gallery.py`.

Image counts, so the numbers do not look inconsistent: 61,319 images arrive; 505 are rejected as blank; 135 more are glitches / test cards / unreadable
(set aside); YOLO ran on **60,679**; 554 of those are frozen frames (a camera repeating the same picture), which gold leaves out, giving **60,125 usable images**.

## Things to know before trusting a number

* **Congestion index** = vehicles ÷ the camera's own 95th percentile, computed separately for daytime and
  dusk/night, because YOLO under-counts after dusk (small vehicles appear only as headlights). Do not compare
  night with day. Hand counts (`docs/yolo_validation.md`) found YOLO (at the old 0.25 threshold) caught about 62% of vehicles by
  day and 48% at dusk/night, motorcycles worst: patterns are trustworthy, absolute counts are too low (see the threshold note below).
* **Problem images**: 135 of 60,814 images (0.2%) are glitches, test cards or too blurred to read. Rules and calibration
  (contact sheets; hazy images with Laplacian variance 60-100 are kept) are in `src/silver_problems.py`; excluding them changes no
  conclusion. Labelling pages have a **Bad image** button; such images are not counted.
* **Detector threshold**: vehicles are counted at YOLO conf 0.15 (was 0.25 until 27 Nov 2026). Five people judged 508 boxes:
  precision 0.95, recall 0.77 at 0.15 versus 0.97 / 0.62 at 0.25 (`python src/round2_eval.py --inbox data/labeling-friends`). Mean vehicles per image rose from 7.1 to 9.0.
  Counts are still below the real number (about 1 vehicle in 5 has no box; people counting images without boxes found YOLO at 0.25 caught
  62% by day and 48% at dusk/night): patterns are trustworthy, absolute counts are too low. See `docs/yolo_validation.md`; the old results are kept in `data/backup/`.
* **Coordinates**: 100 of 100 cameras have a map position (79 BMA, 6 Nominatim, 15 picked by hand: `reference/manual_camera_coordinates.csv`). BMA's public list is unstable
  (the same URL returned 372 rows, later 291), so the 79 project cameras that BMA lists are kept in
  `reference/bma_camera_coordinates.csv` (cameras with no images in this dataset were removed), which is merged into each run. Keep that file in version control.
* **Rain**: Open-Meteo rain is only a moderate match for what the cameras show (daytime AUC 0.69), so the project also uses an
  image-based wetness score (CLIP, AUC 0.95, daytime only; five people labelled 207 images, 13 wet in the daytime consensus). Both gave
  no detectable effect on daytime traffic. See `docs/wetness_validation.md`.
* **Verification by people (round 2)** is done: five teammates returned all three tasks (rain, boxes, counts), kept in `data/labeling-friends/`
  (kit design in `docs/verification_round2.md`, evaluation `src/round2_eval.py`). Raters do not always agree (rain kappa 0.32-0.85), see the docs.
* **PM2.5** is a model (CAMS, ~40 km grid, about four distinct values over Bangkok), not station data; Air4Thai has
  nothing for these dates. Treat PM2.5 results as associations.
* DuckLake note: `CAST(timestamptz AS DATE)` returned a wrong year here, so dates are built from `strftime` text.
* Live sources (OSM, weather) can change over time; re-scraping later may differ slightly from the saved lakehouse.
* `data/` (lakehouse, models, logs, exports) is not meant for version control; the raw images are never modified.
