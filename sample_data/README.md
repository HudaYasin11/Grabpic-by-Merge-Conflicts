# Sample data

Put **consented** event photos (.jpg/.jpeg/.png, subfolders allowed) in `sample_data/photos/`.
No real people's photos are committed to this repository.

Aim for 20-30 photos of 5-8 consenting people, including some group shots.

## Optional ground truth (for threshold calibration)
`sample_data/ground_truth.csv`:
```
filename,person_id
IMG_001.jpg,alice
IMG_002.jpg,bob
```
List photos that show one person. Then run `make evaluate` to get a precision/recall table
and a recommended `MATCH_THRESHOLD` (written to `docs/evaluation.md`).
