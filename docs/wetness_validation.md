# Is the rain measure right? Checking weather data against what the cameras show

**Question:** the project joined hourly rain from Open-Meteo (a ~9 km weather model) to every image. Does "rain" in that
data match what the camera actually sees (wet road, rain)? Can we measure wetness from the images instead?

**Answer in one paragraph.** Five teammates labelled 207 images as dry / wet / raining. On fresh daytime images with a clear human
consensus, the image-based **CLIP wetness score separates wet from dry very well (AUC 0.95)**, the **Open-Meteo rain value only moderately
(AUC 0.69)**. With the project's usual rule (Open-Meteo >= 1 mm/h) only a third of the wet-looking images are flagged; CLIP >= 0.5
catches 95% of them while wrongly flagging 14% of dry ones. So the project uses both measures; the image score is the better one, and
**neither shows a detectable effect on daytime traffic** (below).

Round 2 (people) replaces round 1 (one AI labeller, 60 images), kept at the bottom for the record. Kit design and sampling:
`docs/verification_round2.md`. Returned files: `data/labeling-friends/`. Re-run: `uv run python src/round2_eval.py --inbox data/labeling-friends`.

## Round 2 method (5 people, 207 images)
* 210 images: 150 fresh daytime images drawn in a 3 x 3 grid of Open-Meteo rain band (< 0.1, 0.1-1, >= 1 mm/h) x CLIP band (< 0.25, 0.25-0.5, >= 0.5),
  plus the 60 round-1 images. Labels: dry / wet surface / raining / cannot tell. Kits hold no rain values or CLIP scores.
* Every image goes to two different people. 3 images marked "bad" were dropped (207 left, 178 judged by two or more).
* **Weighted AUC:** because images were drawn by rain band and CLIP band, stratum weights are used, so the way images were chosen does not favour
  either detector. The consensus label needs two raters to agree: 119 of the 146 fresh daytime images have one.

## Round 2 results (fresh daytime images, human consensus)
| detector | AUC (95% interval) |
|---|---|
| Open-Meteo rain (mm/h) | 0.69 (0.57-0.80) |
| **CLIP wetness score** | **0.95** (0.90-0.99) |

| rule | sensitivity (wet found) | specificity (dry kept dry) |
|---|---|---|
| Open-Meteo >= 1 mm/h (project's old rule) | 0.33 | 0.77 |
| CLIP score >= 0.5 | 0.95 | 0.86 |

* About **8%** of daytime images look wet (weighted estimate for the whole daytime set).
* Raters do not agree equally: weighted kappa 0.85 (one pair) down to 0.32 (another pair), 67-97% same label. "Wet road" vs "dry" is a judgement call on
  grey asphalt, so the labels carry real noise. The result is the consensus of two raters per image, but the two rater pairs with kappa 0.32-0.40
  mean the AUC values should not be quoted to more than one decimal.
* Night and dusk are not used to judge detectors: street lights make dry asphalt look wet. CLIP's `p_wet` must not be used after dusk.

## Round 2 limits
* One week, daytime only, and rain is rare (8% wet-looking images): the 119 consensus images contain only **13 wet ones**, so the AUC rests on few examples (hence the wide intervals).
* Humans see the picture, but a wet road and a damp road look alike; two raters can disagree. Images where they disagree are left out of the consensus
  (27 of 146), which may make the task look easier than it is.

## Sanity checks on the whole dataset (daytime camera-hours)
* Cameras agree within the same date-hour: date-hour explains 72% of the variance of camera-demeaned `wet_score`
  (0.01 when shuffled), i.e. it behaves like a city-wide condition, not per-camera noise.
* Wetness is highest on Sat 29 Aug (0.45) and still high on Sun 30 (0.37); lowest Tue-Wed (~0.25). Open-Meteo puts more rain on
  Thu-Fri than the pictures show.
* It also drifts upward through the afternoon (0.21 at 10:00, 0.61 at 18:00) because the light falls: a light artefact, removed
  in the traffic analysis by comparing the same camera at the same hour on different days.
* Spearman correlation with Open-Meteo rain is only 0.18 over all daytime camera-hours (0.06 on weekdays, 0.42 at the weekend, when the wet day and the rainy day coincide).

## Effect on traffic (daytime congestion index, per +1 SD of each measure)
Same fixed-effects design as before (camera x hour-of-day x weekday/weekend), 95% bootstrap interval over cameras:

| measure | all days | weekdays only |
|---|---|---|
| Open-Meteo rain | +0.2% (-0.2, +0.7) | -0.3% (-0.8, +0.2) |
| image wetness score | +0.6% (-0.1, +1.4) | +0.9% (-0.1, +1.8) |
| share of images with p_wet >= 0.5 | -0.4% (-1.0, +0.3) | -0.2% (-1.0, +0.5) |

**Conclusion:** no detectable effect of rain/wetness on daytime congestion in this week, and the better wetness measure does not
change that. The intervals bound the effect within roughly +-2% per SD. Caveats: one week, heavy rain is rare, and YOLO may also
miss more vehicles in rain, which could hide a real drop in traffic.

## What changed in the project
* New pipeline stages `embed` and `wetness`; `gold.camera_hourly` has `wet_score` and `wet_share`; the dashboard's rain section
  now shows this check and the three measures side by side; `validate` has two extra checks.
* The earlier statement "no detectable effect of rain (+0.3%)" rested only on the Open-Meteo measure, which turned out to be a
  weak proxy. It is now supported by an image-based measure as well, with the limits above.

---

## Round 1 (kept for the record): 60 images, one AI labeller
* `src/wetness_sample.py`: 60 images (seed 77), 20 per Open-Meteo rain band, labelled by **Claude (an AI model)**, not a person
  (`data/wetness/labels_claude.csv`). Only the 46 daytime images (9 wet) were used to judge detectors; night labels are unreliable.
* Result: Open-Meteo AUC 0.62 (0.47-0.78), CLIP zero-shot 0.78 (0.58-0.95), logistic probe on the CLIP embedding 0.61 (too few labels).
  Open-Meteo (>= 1 mm/h) found 4 of 9 wet-looking daytime images; two night images with umbrellas were 0.0 mm in Open-Meteo.
* "All images" AUC (0.89 for CLIP) is not meaningful: dark images score high on `p_wet` almost regardless of rain (84% of dark images >= 0.5).
* Round 2 with people gives the same ranking (CLIP better than Open-Meteo) with a clearer gap: 0.95 vs 0.69.
