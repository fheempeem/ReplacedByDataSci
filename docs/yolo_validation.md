# How well does YOLO count vehicles? Checked by people

**Question:** how many of the vehicles a person can see does YOLOv8m (640 px) find, and is the confidence threshold right?

**Answer in one paragraph.** Five teammates judged 508 YOLO boxes and counted vehicles by hand in 38 images. At the threshold the project
uses (**conf 0.15**) **95% of boxes are real vehicles (precision)** and **about 77% of real vehicles get a box (recall)**. At the old
threshold (0.25) recall was only 62%. Two independent checks agree on the 0.25 figure: people counting images with no boxes shown found
YOLO (at 0.25) caught 62% of vehicles by day and 48% at dusk/night. So **patterns are trustworthy, absolute counts are still too low**
(about 1 vehicle in 5 has no box; motorcycles and dark scenes are worst).

Round 2 (people) replaces round 1 (one AI labeller, 40 images), which is kept at the bottom for the record.
Kit design, sampling and evaluation code: `docs/verification_round2.md`, `src/round2_*.py`. Returned files: `data/labeling-friends/`
(copy in `data/round2/returns/`). Re-run: `uv run python src/round2_eval.py --inbox data/labeling-friends`.

## Task 2: judge the boxes (5 people, 59 images, 508 boxes)
Each person saw 24 fresh images (30 day, 15 twilight, 15 night in total, 2-40 boxes each). Every box starts as "correct"; the person clicks only the
wrong ones (not a vehicle / wrong type / duplicate) and enters missed vehicles. Every image was judged by two people. One image marked "bad" was dropped.

| threshold | boxes | precision (95% interval) | recall (95% interval) | count ratio | F1 |
|---|---|---|---|---|---|
| **0.15 (used)** | 508 | **0.95** (0.93-0.96) | **0.77** (0.72-0.82) | 0.81 | 0.85 |
| 0.20 | 455 | 0.96 | 0.70 | 0.73 | 0.81 |
| 0.25 (before 27 Nov 2026) | 400 | 0.97 (0.96-0.98) | 0.62 (0.58-0.67) | 0.64 | 0.76 |
| 0.30 | 361 | 0.98 | 0.57 | 0.58 | 0.72 |
| 0.40 | 285 | 0.98 | 0.45 | 0.46 | 0.62 |
| 0.50 | 216 | 0.99 | 0.34 | 0.35 | 0.51 |
| 0.60 | 165 | 0.99 | 0.26 | 0.26 | 0.41 |

* **Why 0.15:** lowering the threshold from 0.25 to 0.15 adds real vehicles, not junk. Boxes with conf 0.15-0.25 (216 ratings) were marked real vehicles
  **84%** of the time (97% at >= 0.25). Precision falls only from 0.97 to 0.95 while recall rises from 0.62 to 0.77. Mean vehicles per image went from 7.1 to 9.0.
* By light: precision overall 0.96 day, 0.93 night, 0.92 twilight; in the 0.15-0.25 band 0.84 / 0.84 / 0.86.
* Among boxes that are real vehicles, the type is right 93% of the time; 2.4% of boxes are duplicates and 3.1% are not vehicles.
* Judges agree: 95-97% same verdict on "is it a real vehicle?" (kappa 0.48-0.78; kappa is low when nearly every box is correct, so 96% agreement can still give 0.48).

## Task 3: count by hand, no boxes shown (5 people, 38 images, round-1 sample)
These are the 40 round-1 images (2 marked bad). YOLO counts here are the old **conf 0.25** run, so the numbers compare with the 0.25 row above.

| group | YOLO found this share of the vehicles people counted |
|---|---|
| day | **0.62** (22 images) |
| dusk / night | **0.48** (16 images) |
| all | 0.56 |

* Counters differ by person: individual shares range from 0.46 to 1.00 (one person counted only one image), and the mean total per image for
  paired counters differs by 0.2-5 vehicles. That is the honest size of the uncertainty in "ground truth".
* The AI-made counts used in the dashboard average 12.6 vehicles per image against 12.7 for the human average: Spearman 0.89, i.e. images
  with more traffic are ranked as having more traffic.
* Agreement with Task 2: recall 0.62 at 0.25 from boxes, 0.62 by day from counting. Two different designs, same answer.

## What it means for the project
* **Safe:** relative comparisons (weekday vs weekend, hour of day, camera vs camera after per-camera normalisation).
* **Not safe:** absolute vehicle counts (about 1 in 5 missed at 0.15, 2 in 5 missed at dusk/night), motorcycle counts, and day vs night comparisons.
  The dashboard therefore keeps day and dark apart and uses a congestion index (vehicles / the camera's own 95th percentile).
* Averaging about 6 images per camera-hour reduces image-level noise.

## Limits
* Recall is slightly optimistic: vehicles YOLO found only below 0.15 are not in the denominator of Task 2.
* In Task 2 a judge sees the detector's guess, and people tend to agree with what is shown, so precision may be a bit high. Two judges per image and
  the agreement figures limit this effect but do not remove it. The counting task (Task 3) has no boxes, so it is the independent check on recall.
* Task 3 is small (38 images, 5 counters, each image counted by up to two people).
* One week, public CCTV: this validates the measure, it does not add data.

---

## Round 1 (kept for the record): 40 images, one AI labeller
* `src/validation_sample.py`: 40 images drawn at random (seed 2026), stratified by light regime (24 day, 8 twilight, 8 night), frozen frames excluded.
  Counted blind by **Claude (an AI model)**, not a person; files `data/validation/manual_counts_claude.csv`; compared by `src/validation_compare.py`.
* Result at conf 0.25: YOLO / manual = 0.57 overall (0.64 day, 0.47 dusk/night); motorcycles 0.19 by day. Same story as the human count.
* Round 1 tested other settings on the same 40 images (hypotheses only): bigger images (960, 1280 px) did not help; **640 px / conf 0.15** looked best
  (day 0.84, dusk/night 0.60, no over-counting). Round 2 on fresh images with people confirmed that lowering to 0.15 is worthwhile, but the measured
  recall at 0.15 is **0.77** overall (round 1 had estimated 0.84 by day and 0.60 at dusk/night), a reminder that a setting tuned and tested on the same images looks better than it is.
* Motorcycle recall stayed low (<= 0.29) in every setting, so it would need a different model.
