# June 2026 retrospective NDVI comparison

Completed 2026-12-24. All 14 archived RAWs acquired June 4–6 were processed with the three frozen methods from `historical_ndvi_run.py`. No RAWs, model coefficients, or production defaults were changed. Eleven tray views have matching calibrated MAPIR Survey3N RGN TIFFs; the June 5 pot (19:45:49), June 6 shrub (11:22:13), and June 6 lawn (11:22:59) have no matching MAPIR reference in the archive for those dates and are included only in the three-method comparison.

## Reproduction

```powershell
python -m experiments.narrowband_reconstruction.june_ndvi_run
python -m experiments.narrowband_reconstruction.june_gold_check
python -m experiments.narrowband_reconstruction.june_summary
python -m pytest tests/test_narrowband_historical_ndvi.py tests/test_narrowband_fullres.py tests/test_narrowband_saturation.py tests/test_narrowband_physics.py tests/test_narrowband_tiles.py tests/test_comparison.py tests/test_narrowband_june_gold.py -q
```

38 focused tests passed. Output directory: `outputs/experiments/narrowband_reconstruction/june_ndvi_v1/`.

## Methods and matching

Old Macbeth 3x3 color CCM + uncorrected IR (diagnostic, not previous NDVI baseline); old `flat_patch_v1` quadratic R/G/IR correction; new narrowband native CFA + 4x4 affine ridge reconstruction. All three use their original preprocessing/normalization settings. Compare common valid input support on manually outlined tray interiors, excluding the marker and target patches with a margin. Select a same-date reference and marker transform by original, uncorrected IR intensity and texture correlation, not NDVI. All 10 candidate calibrated MAPIR TIFFs are considered across the three days. Registration is approximate and parallax remains; use 32x32 RAW-pixel blocks, with 16x16 sensitivity analysis, requiring at least 95% valid 4x4 RAW tiles in each block. 83.5–85.4% of tray pixels are retained before block filtering. Mean metrics below give each capture equal weight.

## Mean tray NDVI RMSE versus MAPIR

| Date | Matched | Old Macbeth CCM | Old flat_patch_v1 | New native ridge |
|---|---:|---:|---:|---:|
| June 4 (calibration day) | 4 | .176 | .345 | **.110** |
| June 5 | 3 | .183 | .161 | **.113** |
| June 6 | 4 | .240 | .239 | **.102** |
| June 5–6 | 7 | .216 | .206 | **.107** |
| All | 11 | .201 | .256 | **.108** |

## All 11 matched images

| Method | Mean NDVI | Mean bias | Mean RMSE | Mean MAE | Mean per-image Pearson r |
|---|---:|---:|---:|---:|---:|
| MAPIR reference | .399 | — | — | — | — |
| Old Macbeth CCM | .247 | -.152 | .201 | .172 | .347 |
| Old flat_patch_v1 | .625 | +.226 | .256 | .233 | .685 |
| New native ridge | .356 | -.043 | .108 | .086 | .714 |

The new model reduces the old flat-patch mean RMSE by approximately 58% overall and 48% on June 5–6. It has lower RMSE in 10 of 11 matches; old flat-patch is slightly better on June 5 19:45:30 (.105 vs .114). Old flat-patch has better correlation on June 4 and June 5 but overestimates absolute vegetation NDVI. New ridge tends to underestimate NDVI slightly and may compress contrast. At 16x16 the overall mean RMSEs are .208/.268/.119 (Macbeth/flat/ridge); on the full-frame common overlap at 32x32 they are .236/.216/.160. Thus the aggregate ordering favors new ridge over both alternatives even under these changes.

Limitations: June 4 includes the original flat-patch calibration (same-date MAPIR paired target); June 5–6 are not coefficient-fit data but were part of prior validation, so neither is a strict blinded study. Repeated views of the same tray are not independent scenes. MAPIR is a comparison reference rather than metrological ground truth. Exposure, gain and exact historical filter settings are not independently established. Results justify further evaluation of the ridge matrix for scientific NDVI, not replacing the production workflow without additional independent trials.

## Outputs

- `june_MAPIR_examples.png`: first matched capture of each date, shared scale and coverage.
- `june_MAPIR_comparison.png`: all 11 matched views; `june_registration_QA.png`: original measured IR registration QA.
- `june_NDVI_comparison.png`: all 14 captures compared without gold reference.
- `june_MAPIR_metrics.csv`, `june_MAPIR_report.json`, `june_MAPIR_summary.json`: accuracy metrics, candidate pair selection, and sensitivity analysis.
- `june_ndvi_metrics.csv`, `june_ndvi_report.json`: all raw comparisons.
- Per capture: full-resolution floating-point `*_NDVI.tiff` and preview PNGs (three methods), common mask, RGB preview, and for matched captures registered MAPIR comparison and tray mask.
