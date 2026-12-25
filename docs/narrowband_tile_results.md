# Narrowband reconstruction — exploratory tile-resolution results

2026-12-24. Six captures, one outdoor scene, native 400 x 350 CFA tile grid. This is a proof of concept, not a validated calibration. The existing production pipeline remains untouched.

## Reproduction

From the repository root:

```powershell
python -m experiments.narrowband_reconstruction.tile_run
python -m experiments.narrowband_reconstruction.tile_run --black-dn 100 --out outputs/experiments/narrowband_reconstruction/tile_black100
python -m experiments.narrowband_reconstruction.tile_run --black-dn 200 --out outputs/experiments/narrowband_reconstruction/tile_black200
python -m pytest tests/test_narrowband_tiles.py -q
```

The experiment reads the six named RAWs from `C:\Users\jayal\droid-data\raw` and writes generated data to the Git-ignored `outputs/experiments/narrowband_reconstruction/tile_v1/` folder by default. Use `--raw-dir` or `--out` to override. `tile_report.json` contains file hashes, CFA phase statistics, masks' coverage, panel measurements, geometric transforms, response matrices, coefficients and model metrics. `DB_grouped_metrics.csv`, `DB_grouped_cv_scatter.png` and `DB_grouped_candidate_comparison.png` are primary review products. The latter illustrates an all-region fit, not held-out prediction; black denotes missing/invalid comparison pixels, not zero reflectance.

Verification: all four new unit tests passed. The full suite reported 58 passed and 19 warnings, but also printed a native Windows exception diagnostic during an existing candidate-target test (execution continued to completion). No existing production source was modified to address it.

## Sensor and reference QC

All six images decode and identify ArUco 830. The physical CFA order in the stored RAW is consistent with the current ISP's initial horizontal flip: `[G R G B; IR G IR G; G B G R; IR G IR G]`. Phase statistics in the reference exposures support the assignment. The marker moves substantially between frames, so explicit registration is necessary. Marker-based homography or similarity transforms were selected against three approximate independent scene landmarks (mean residuals: R 2.34, G 2.36, B 4.66 and IR 2.68 tile pixels). These are manual QA estimates, not precise landmark ground truth. Each model ROI was placed in a visually stable leaf, moss or board interior. Registration remains a material source of uncertainty, especially along narrow leaves and edges.

No dark frame was available; the primary run assumes 0 DN black offset, with 100 and 200 DN sensitivity runs. The 3500 DN conservative exclusion threshold is based on the plateau around 3510–3520 DN. A tile is invalid in a channel if even one native photosite for that channel is excluded, and image warping rejects interpolated values involving invalid samples. Zero clipped values at 4095 would otherwise miss the issue.

Bright panels P1 and P2 were clipped for most visible bands. The nominal G sites are invalid throughout P3 and only 38.5% of inset P4 tiles are valid. Therefore R/B/IR scale uses both dark panels P3/P4 and G scale uses P4 alone, estimating its equivalent G-site brightness from matched, valid G/B photosites of the same panel (137 tiles; median G/B ratio 3.158). The P3 green proxy gives 0.442 on the provisional scale versus target 0.314 and is **not a fit anchor**. No proxy values were substituted for clipped G reference pixels. The panel anchors are averages of the earlier MapIR measurements, not independently measured 450/532/630/850 nm reflectances. All errors and NDVI results are therefore on a provisional relative scale.

Usable area of aligned individual reference channels over the whole master tile grid: R 65.8%, G 52.6%, B 55.8%, IR 91.8%. These are per-band fractions, not common four-channel overlap. The no-filter scene is too clipped for meaningful matched testing: only two regions met the grouped coverage requirement, and none of the original test tiles was jointly valid. No comparative no-filter accuracy claim is made.

## Empirical narrowband response matrix

Ratios are relative to the nominal photosite response in each filtered capture; rows are physical photosite classes and columns are optical filter bands. This is a within-filter empirical response matrix on valid training regions, not the broadband DB850 forward matrix.

| Photosite | R630 | G532 | B450 | IR850 |
|---|---:|---:|---:|---:|
| R | 1.000 | 0.368 | 0.434 | 1.016 |
| G | 0.431 | 1.000 | 0.448 | 0.974 |
| B | 0.205 | 0.423 | 1.000 | 0.984 |
| IR | 0.207 | 0.282 | 0.377 | 1.000 |

The narrowband 850 nm response is nearly equal across all photosites. Thus measured NIR light substantially mixes into RGB. The empirical response matrix condition number is 8.35 (7.29 and 6.12 for 100/200 DN assumed black level). The standardized DB850 design matrix in the initial spatial split has condition number 45.6: inputs are highly correlated and unrestricted unmixing is unreliable with this scene alone.

## Results: spatially grouped cross-validation

The predetermined train/validation/test split was inadequate after the QC masks: 1020/49/396 valid tiles, only one validation region. Therefore an exploratory post-QC leave-one-region-out analysis was added, including eight of thirteen regions with at least 20 valid tiles and 50% coverage (1,398 total tiles). Each outer ROI is held out of coefficient fitting; ridge strength can be selected on inner ROI folds. Reference calibration uses the physical panels, not scene folds. The preliminary split result is not used as a validation claim.

Metrics below are the arithmetic means of the individual outer-region RMSEs, so larger ROIs do not dominate. All four channels use the provisional reflectance-like scale. Lower is better.

| Method | Red RMSE | Green RMSE | Blue RMSE | NIR RMSE | RGB RMSE | NDVI RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Independent channel gains | 0.081 | 0.023 | 0.032 | 0.073 | 0.053 | 0.190 |
| Independent gains + offsets | 0.079 | 0.023 | 0.029 | 0.075 | 0.051 | 0.202 |
| Unregularized 4 x 4 affine | 0.064 | 0.032 | 0.023 | 0.103 | 0.045 | 0.184 |
| Ridge 4 x 4 affine, alpha = 0.01 | 0.058 | 0.027 | 0.022 | 0.095 | 0.042 | 0.161 |
| Nested selection (inner folds only) | 0.067 | 0.026 | 0.025 | 0.098 | 0.046 | 0.182 |

The fixed ridge model is the best retrospective candidate on the mean-region composite score across all three assumed black levels; this is a **post-hoc comparison** and requires independent validation. At 0 DN it decreases region-mean R, B and RGB RMSE by approximately 28%, 32% and 21%, respectively, and NDVI RMSE by 15%, but increases NIR RMSE by about 31% and green RMSE by 17%. Moreover, pooled pixel NDVI RMSE worsens from 0.224 to 0.246 (nested selection: 0.271), driven by errors in some large regions. No model improves all endpoints. The nested selected result is a less optimistic model-selection estimate, but still obtained from one scene.

The approximate references and alignment are not sufficiently accurate for a claim of absolute NDVI or true color accuracy. The plots in the output folder illustrate both noticeable unmixing benefits and large masked areas. The current openRGB-IR/Malvar full-resolution and production reflectance baselines are deferred until the subsequent demosaicing phase, since the present comparison isolates native tile spectral correction.

## Recommended next step

Do not promote the reconstructed candidate to `flat_patch_v1`. Complete spectral validation at tile resolution on an independent repeat capture set before exploring more complex high-resolution interpolation:

1. Reduce exposure/gain enough that the brightest patch and leaves remain below the observed effective limit in all filters, especially BN532, DB850 and no-filter. Repeat after checking per-CFA histograms (not only nominal 4095).
2. Lock camera, board, focus and scene position; swap filters without moving camera and minimize the time separation/illumination drift. Capture applicable dark/flat frames and multiple same-filter replicates if possible.
3. Confirm panel reflectance at 450/532/630/850 nm, preferably use documented neutral reference standards. Add multiple spectrally distinct colors/materials; scene diversity is especially important for fitting a stable four-channel matrix.
4. Freeze the existing gain and ridge candidates and test them unchanged on the repeat scene; evaluate the 4x4 mixing approximation and condition/noise amplification.
5. Only then build the full-resolution comparison with openRGB-IR/Malvar and guided demosaicing, keeping tile-resolution results as the spectral baseline. If a new unsaturated capture cannot be acquired immediately, continue with this dataset only as an exploratory algorithm-development test, not quantitative certification.
