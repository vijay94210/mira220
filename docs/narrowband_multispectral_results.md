# Multispectral extraction and vegetation index validation

2026-12-24. Same existing six-filter outdoor experiment, DB850 as the only inference input. The narrowband measurements are the targets (not MAPIR image matching); their pre-existing scalar panel anchors remain provisional earlier MAPIR-derived averages. No raw files or production defaults were modified.

## Reproduce

```powershell
python -m experiments.narrowband_reconstruction.multispectral_run
python -m experiments.narrowband_reconstruction.multispectral_summary
python -m pytest tests/test_narrowband_multispectral.py tests/test_narrowband_filter_leakage.py tests/test_narrowband_fullres.py tests/test_narrowband_physics.py -q
```

23 focused tests passed. Outputs in `outputs/experiments/narrowband_reconstruction/multispectral_v1/`.

## Reference correction

Use existing aligned reference and direct-measurement provenance (code 1). Retain current panel gains; no independent bandwidth multiplier. Fixed hypothetical leakage fractions from previous typical-filter/QE sensitivity: red .08, green .06, blue .01; half-fraction sensitivity red .04, green .03, blue .005. Conditional label `C_clean=(C_measured-f*NIR)/(1-f)`. NIR is unchanged. This assumes BN850 represents the reflectance of broadband NIR leaking into the visible filters; true leakage may differ, particularly beyond 1000 nm. Negative or missing targets are invalid, not clipped to zero, and IR and the respective measured color must be direct. Six red reference tiles become invalid for the nominal hypothesis, none of the eight pre-existing evaluation ROIs is lost. The targets are conditional corrected estimates, not independently measured truth. No proxy or lower-bound labels are used for this fit.

## Holdout and model comparison

Leave one of the original eight ROIs out of fitting, same regions and 1,152 fully direct/valid tiles as the prior full-resolution experiment, even under both leakage hypotheses. Predictions are tile means of 1600x1400 native CFA tent interpolated input, linear DN/3500 with assumed black offset zero. Training uses partial direct labels and equal ROI weighting. Test mask excludes pixels with any screened clipped/low RAW site within six pixels. All nine methods use identical complete-case channel test support; partial direct channel-specific scores are also reported. Fit direct ridge, constrained subtraction, full-resolution-input fit variants, and hybrids retaining refitted ridge RGB heads with either constrained IR extraction or a direct fitted gain on IR. Include original models reproduced exactly and algebraic post-correction of existing ridge. No indices or MAPIR predicted errors used for model selection. Select by mean of four equal-weighted region-mean channel RMSEs, retrospectively, not unbiased performance estimation.

### Region-mean RMSE to nominal conditional reference

| Method | R | G | B | IR | Four-band mean |
|---|---:|---:|---:|---:|---:|
| Existing native ridge | .0592 | .0346 | .0205 | .0883 | .0507 |
| Existing constrained IR | .0687 | .0344 | .0211 | .0819 | .0515 |
| Existing ridge + leakage transformation | .0482 | .0278 | .0206 | .0883 | .0462 |
| Refit ridge | .0482 | .0278 | .0206 | .0883 | .0462 |
| Refit constrained IR | .0566 | .0266 | .0206 | .0819 | .0464 |
| Refit on native input tile average | .0514 | .0281 | .0192 | .0924 | .0478 |
| Refit on native input, lower ridge penalty | .0484 | .0305 | .0199 | .1047 | .0509 |
| Refit ridge RGB + constrained IR | .0482 | .0278 | .0206 | .0819 | .0446 |
| **Refit ridge RGB + separate IR gain** | **.0482** | **.0278** | .0206 | **.0728** | **.0424** |

Best candidate reduces mean equal-region channel RMSE by ~16% relative to the existing ridge evaluated against these same conditional labels. Refitting corrected visible targets is practically equivalent to algebraically transforming the existing ridge outputs; this is expected for a fixed linear target transform with similar training masks. No benefit from lower ridge regularization overall. The same hybrid candidate is best with half leakage fractions. In the original measured-filter space, remix the hypothetical corrected predictions into the measured bands before scoring; existing ridge RMSEs .0480/.0290/.0204/.0883, hybrid .0474/.0289/.0204/.0728. Thus IR gain gives the main measured-space improvement; genuine absolute R/G enhancement is unestablished. Equal-channel average .0464 vs .0424, approximately 9% reduction. IR correlation .791→.855 and slope .740→.899, whereas R/G/B candidate r .747/.943/.868 and slopes .993/1.270/.802. Direct IR gain-only head does not explicitly subtract residual visible crosstalk; keep constrained hybrid as alternative for next independent validation.

### Vegetation indices

All are calculated from linear channels, not white-balanced previews. ExG here is the **unnormalized** `2G-R-B`. Ratio indices require nonnegative needed inputs and denominator >.02 (EVI >.05); common defined sites for all methods, 1,152 except VARI 1,150. EVI is provisional because its additive constant assumes a calibrated reflectance scale. Pooled RMSE and Pearson r match the plotted scatter; region-mean RMSE is distinct, and reported in CSV/JSON.

| Index | Formula | Old pooled RMSE | Hybrid pooled RMSE | Hybrid pooled r | Leaf-only hybrid RMSE | Leaf-only hybrid r |
|---|---|---:|---:|---:|---:|---:|
| GLI | (2G-R-B)/(2G+R+B) | .198 | .225 | .251 | .087 | .831 |
| ExG | 2G-R-B | .097 | .103 | .149 | .052 | .855 |
| VARI | (G-R)/(G+R-B) | .402 | .465 | .469 | .164 | .875 |
| NDVI | (IR-R)/(IR+R) | .247 | .257 | .542 | .057 | .974 |
| GNDVI | (IR-G)/(IR+G) | .147 | .117 | .574 | .065 | .893 |
| ENDVI | (IR+G-2B)/(IR+G+2B) | .152 | .196 | .209 | .073 | .439 |
| EVI | 2.5(IR-R)/(IR+6R-7.5B+1) | .253 | .235 | .750 | .158 | .900 |

Only GNDVI and EVI have lower pooled RMSE overall; NDVI region-mean RMSE improves .1571→.1420 but pooled RMSE worsens slightly. Other indices remain sensitive to channel residuals and denominator. Additional material-stratified analysis is exploratory and based on existing ROI names: four leaves (210 tiles), two moss ROIs (490 tiles), two board ROIs (452 tiles). Leaf-only correlations are encouraging, especially NDVI/GNDVI; do not treat spatially correlated samples of four leaves as independent vegetation population. Moss NDVI r -.252, RMSE .265; moss GNDVI r .031, RMSE .111. Not good enough for general material-independent index quantification. The large moss ROI contributes substantial weight to pooled metrics; apparent disagreement may include registration and illumination differences, narrowband reference uncertainty and model transfer. Investigate moss/different materials and illumination on a new controlled capture rather than optimizing solely to these ROIs. The comparison maps deliberately show the shared support; large gray regions reflect actual saturation/invalid reference, not zero reflectance.

## Experimental matrix

`hybrid_multispectral_model.yaml` stores exact coefficients, offset, input scale, black assumption and convention (`[R_m,G_m,B_m,IR_m] @ A + b`). The output IR uses `0.837448 * IR_m` for input DN/3500. The selected CCF is an all-region fit for exploratory rendering/inference, distinct from held-out fold coefficients used in metrics. The last column has zeros except IR's gain and zero intercept. No deployment changes.

## Products

- `new_RGB_preview.png` (display-white-balanced only), `new_R_G_B_IR.tiff`, `new_R.tiff`, `new_G.tiff`, `new_B.tiff`, `new_IR.tiff`, `input_support_mask.tiff`; scientific arrays preserve unsupported pixels as NaN and do not tone-correct or white-balance.
- `new_GLI.tiff`, `new_ExG.tiff`, `new_VARI.tiff`, `new_NDVI.tiff`, `new_GNDVI.tiff`, `new_ENDVI.tiff`, `new_EVI.tiff`; full-resolution predictions at supported input pixels.
- `reference_measured_R_G_B_IR.tiff`, `reference_leakage_adjusted_R_G_B_IR.tiff`, `reference_adjusted_valid_R_G_B_IR.tiff`, `reference_*` index TIFFs at reference tile resolution, with invalid values NaN.
- `channel_correlation.png`, `observed_band_correlation.png`, `channel_comparison.png`, `index_correlation.png`, `index_comparison.png`, `new_index_overview.png`, `index_by_material.png`, all generated without MAPIR matching.
- `channel_metrics.csv`, `index_metrics.csv`, `heldout_channel_points.csv`, `heldout_index_points.csv`, `multispectral_report.json`, `index_vegetation_subset_metrics.json`: results, all hypothesis/fit variants and fold matrices, sample coverage.

Recommended next: locked geometry, rapidly swapped filters, exposure chosen to keep all reference/photosites below 3500, measured dark and spectral panel data, add the shortpass to visible reference captures to isolate red/green leaks, repeat independently across species, fresh/dry leaves, moss, soil and lighting. Test the frozen hybrid ridge+gain and constrained IR alternatives without tuning on test data. For quantitative vegetation indices, evaluate by material and per scene, not just pooled pixels. Do not use MAPIR-matching supervision when the target is general R/G/B/IR reconstruction.

## Frozen baseline registration

The exact candidate is now checked in as `config/models/multispectral_hybrid_v1.yaml`, including raw capture hashes and the same-scene validation summary. The new opt-in command can process a DB850 RAW without any experiment output folders or gold images:

```powershell
python -m mira220 process-multispectral "C:\Users\jayal\droid-data\raw\db850-capture.raw"
```

The existing `flat_patch_v1` production NDVI default remains unmodified. Install the experiment requirements before use. Preserve this baseline when developing future competitors; create a new named model version instead of overwriting these coefficients.

Baseline registration verification: the new opt-in CLI processed the original DB850 RAW and reproduced the previous selected scientific R/G/B/IR TIFF and all seven index TIFFs exactly, including NaNs. Forty focused narrowband/baseline tests passed.
