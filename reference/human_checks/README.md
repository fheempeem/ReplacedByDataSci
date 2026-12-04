# Human checks: returned labels (anonymised)

Five teammates labelled images for round-2 verification (`docs/verification_round2.md`). Their names are replaced by `rater1`-`rater5`
(the number is the person number the kit was built for). The files hold only their labels; the kits' answer files are in `hidden/`
(detector boxes and confidence, Open-Meteo rain, which two people got which image) and `validation/` (round-1 counting sample and the
detector's counts for it).

| folder | what | copy to |
|---|---|---|
| `returns/` | boxes / rain / counts CSVs, one per person per task | `data/round2/returns/` |
| `hidden/` | `boxes_hidden.csv`, `box_images_hidden.csv`, `rain_hidden.csv`, `assignments.csv` | `data/round2/hidden/` |
| `validation/` | `sample_blind.csv`, `sample_yolo_hidden.csv`, `manual_counts_claude.csv` | `data/validation/` |

Re-run the evaluation (needs the lakehouse for the rain/CLIP columns and `data/export/` for the dashboard file it writes):

```powershell
Copy-Item reference/human_checks/hidden/*.csv data/round2/hidden/ -Force
Copy-Item reference/human_checks/validation/*.csv data/validation/ -Force
uv run python src/round2_eval.py --inbox reference/human_checks/returns
```
Do not leave older files with real names in `data/round2/returns/`, or the same person is counted twice.
