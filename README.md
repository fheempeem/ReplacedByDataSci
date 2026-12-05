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
| validate | `src/validate.py` | check | 17 cross-stage consistency checks |

Analysis used by the dashboard lives in `src/analysis.py` (K-Means, rain/PM2.5 effect with camera × hour fixed
effects and bootstrap intervals, anomaly z-scores).

## Project layout

| where | what |
|---|---|
| `run_pipeline.py` | runs the 13 stages above end to end (`--list`, `--dry-run`, `--from`, `--only`, `--skip`) |
| `src/bronze.py`, `silver_*.py`, `gold.py`, `export_gold.py`, `validate.py` | the pipeline stages, one script per stage; `common.py` holds the shared paths and the lakehouse helper |
| `src/scrape_cameras.py`, `scrape_environment.py`, `scrape_osm.py` | web scraping (camera coordinates, weather and PM2.5, places); raw responses go to `data/raw_scrape/` |
| `src/app.py`, `analysis.py`, `camera_names.py` | the Streamlit dashboard, its statistics (K-Means, rain/PM2.5 effects, anomalies) and readable camera names |
| `src/where_when.py`, `weekend_pattern.py`, `school_morning.py`, `eda*.py` | analyses behind `docs/` (where/when, weekend and rail stations, school test, exploratory analysis) |
| `src/round2_*.py`, `validation_*.py`, `wetness_*.py`, `agreement.py`, `annotate.py`, `make_labeling_kit.py`, `image_problems*.py` | tools used for the checks by people (labelling kits, evaluation) |
| `reference/` | camera coordinates (`bma_camera_coordinates.csv`, `manual_camera_coordinates.csv`) and the anonymised labels (`human_checks/`) |
| `docs/` | write-ups: `eda.md`, `where_when.md`, `weekend_pattern.md`, `school_morning.md`, `yolo_validation.md`, `wetness_validation.md`, `verification_round2.md` (charts in the sub-folders) |
| `data/` | not in git, except `data/export/*.parquet` (what the dashboard reads); the lakehouse, models, raw scrapes and images stay local |

## Exploratory data analysis

`docs/eda.md` (Thai text, English charts in `docs/eda/`): how complete the data is, image problems (the 27 Aug morning outage, blank frames at
07:00-08:59, camera 150 frozen for ~25 h), traffic patterns, rain/PM2.5/places, camera positions and names. Rebuild the charts with
`uv run python src/eda.py`, `src/eda_issues.py` and (optional photo gallery, stays in `data/`) `src/eda_gallery.py`.

Image counts, so the numbers do not look inconsistent: 61,319 images arrive; 505 are rejected as blank; 135 more are glitches / test cards / unreadable
(set aside); YOLO ran on **60,679**; 554 of those are frozen frames (a camera repeating the same picture), which gold leaves out, giving **60,125 usable images**.

## Where and when is traffic heavy?

`docs/where_when.md` (Thai text; `uv run python src/where_when.py`): 20 cameras are busy all day (e.g. Thiam Ruam Mit, Victory Monument,
Ratchawithi 6), 5 are busy only at their peak. On weekdays the city-wide average peaks at 17:00 and 45 cameras peak at 16-18 h, 30 at
07-09 h; at the weekend no camera peaks in the morning and 72 peak at 11-14 h. Counts are YOLO counts (about 1 in 5 vehicles missed), so they rank
and compare cameras but are not true volumes; camera 'vehicles per image' also depends on what each camera sees.

## Weekend pattern and rail stations

`docs/weekend_pattern.md` (Thai text; `uv run python src/weekend_pattern.py`): 92 of 100 cameras are quieter at the weekend (median 0.82 of the weekday
level), 8 are not (e.g. Wongwian Yai, Chatuchak Park). Cameras with a rail station within 300 m lose less traffic at the weekend (+0.08, 95% interval
+0.03 to +0.14; the only one of 8 kinds of place that survives a Bonferroni correction; also holds on Sunday and on Saturday alone). This is an
exploratory association, not a cause.

## Do places around a camera change its traffic?

Tested one hypothesis fixed in advance (`docs/school_morning.md`, `uv run python src/school_morning.py`): cameras with a school within 500 m
have a stronger weekday morning peak. **No difference was found** (morning share +0.02, 95% interval -0.07 to +0.10, 99 cameras, controlled
for distance to the city centre and traffic level). The test is small (4 weekdays, 81 sites), so it rules out only large effects. The camera
without a verified position (1362) is left out of this analysis.

## Things to know before trusting a number

* **Congestion index** = vehicles ÷ the camera's own 95th percentile, computed separately for daytime and
  dusk/night, because YOLO under-counts after dusk (small vehicles appear only as headlights). Do not compare
  night with day. Hand counts (`docs/yolo_validation.md`) found YOLO (at the old 0.25 threshold) caught about 62% of vehicles by
  day and 48% at dusk/night, motorcycles worst: patterns are trustworthy, absolute counts are too low (see the threshold note below).
* **Problem images**: 135 of 60,814 images (0.2%) are glitches, test cards or too blurred to read. Rules and calibration
  (contact sheets; hazy images with Laplacian variance 60-100 are kept) are in `src/silver_problems.py`; excluding them changes no
  conclusion. Labelling pages have a **Bad image** button; such images are not counted.
* **Detector threshold**: vehicles are counted at YOLO conf 0.15 (was 0.25 until 27 Nov 2026). Five people judged 508 boxes:
  precision 0.95, recall 0.77 at 0.15 versus 0.97 / 0.62 at 0.25 (`python src/round2_eval.py --inbox reference/human_checks/returns`, see `reference/human_checks/README.md`). Mean vehicles per image rose from 7.1 to 9.0.
  Counts are still below the real number (about 1 vehicle in 5 has no box; people counting images without boxes found YOLO at 0.25 caught
  62% by day and 48% at dusk/night): patterns are trustworthy, absolute counts are too low. See `docs/yolo_validation.md`; the old results are kept in `data/backup/`.
* **Coordinates**: 99 of 100 cameras have a map position (84 BMA, 4 Nominatim, 11 picked by hand: `reference/manual_camera_coordinates.csv`). Camera 1362 (Samsen junction) is left without one on purpose (`UNVERIFIED` in `src/scrape_cameras.py`): its traffic is used, but it is not on the map and not in place-based analyses. Where the BMA page later listed a camera that was picked by hand, BMA wins; the four such cameras (1060, 178, 179, 196) agreed with our hand-picked point to within 12-27 m. BMA's public list is unstable
  (the same URL returned 372 rows, later 291), so the 79 project cameras that BMA lists are kept in
  `reference/bma_camera_coordinates.csv` (cameras with no images in this dataset were removed), which is merged into each run. Keep that file in version control.
* **Rain**: Open-Meteo rain is only a moderate match for what the cameras show (daytime AUC 0.69), so the project also uses an
  image-based wetness score (CLIP, AUC 0.95, daytime only; five people labelled 207 images, 13 wet in the daytime consensus). Both gave
  no detectable effect on daytime traffic. See `docs/wetness_validation.md`.
* **Verification by people (round 2)** is done: five teammates returned all three tasks (rain, boxes, counts), kept, with names replaced by rater1-5, in `reference/human_checks/`
  (kit design in `docs/verification_round2.md`, evaluation `src/round2_eval.py`). Raters do not always agree (rain kappa 0.32-0.85), see the docs.
* **PM2.5** is a model (CAMS, ~40 km grid, about four distinct values over Bangkok), not station data; Air4Thai has
  nothing for these dates. Treat PM2.5 results as associations.
* DuckLake note: `CAST(timestamptz AS DATE)` returned a wrong year here, so dates are built from `strftime` text.
* Live sources (OSM, weather) can change over time; re-scraping later may differ slightly from the saved lakehouse.
* `data/` (lakehouse, models, logs, exports) is not meant for version control; the raw images are never modified.
