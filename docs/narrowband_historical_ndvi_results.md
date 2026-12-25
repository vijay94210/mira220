# Historical RAW NDVI transfer comparison

2026-12-24. Nine representative RAW captures dated before June 2026, selected on date and scene content (not NDVI results) from the existing local `openRGB-IR` and OneDrive archive. No model coefficients were refitted and no RAWs or production configuration were changed.

## Reproduce

```powershell
python -m experiments.narrowband_reconstruction.historical_ndvi_run
python -m experiments.narrowband_reconstruction.historical_gold_check
python -m pytest tests/test_narrowband_historical_ndvi.py tests/test_narrowband_fullres.py tests/test_narrowband_saturation.py tests/test_narrowband_physics.py tests/test_narrowband_tiles.py -q
```

Default output: `outputs/experiments/narrowband_reconstruction/historical_ndvi_v1/`. All nine RAWs processed successfully; 28 focused tests passed.

## Compared methods

1. **Old Macbeth 3×3 CCM** (`rgbir-calibration/reports/macbeth_four_frame_ccm_fit.json`). Original IRC 0.5, BLC and Malvar preprocessing from the matching config. Apply the old matrix to linear visible measurements and combine its corrected red with uncorrected IR on the same DN scale. This is a diagnostic NDVI estimate, **not** the historically validated NDVI workflow. The Macbeth fit was based on per-image percentile-scaled chart detections; we preserve linear values without repeating display clipping/quantization, and uniform common scaling cancels from the ratio. The old matrix targets visible color, not physical narrowband red/NIR reflectance.
2. **Previous `flat_patch_v1` NDVI baseline**. Original BLC/Malvar, IRC 0, normalization /4095, original fitted quadratic reflectance correction. This model was trained on June 4 MapIR-calibrated flat patches; these older scenes were not used for that fit.
3. **New native CFA + 4×4 ridge CCM**. Direct same-CFA interpolation, zero offset /3500 DN, December narrowband experiment's frozen all-region coefficients.

Each scientific comparison requires an intact 6-RAW-pixel neighborhood below the conservative 3500 DN screening threshold and defined NDVI from all three methods. Negative red/NIR or denominator <=0.02 is excluded. (Flat-patch outputs retain their original [0,1] clipping.) All previews use the same NDVI color scale -0.2 to +0.7; gray indicates excluded/undefined. Unmasked per-method images and float NDVI arrays are also available. Differences against the old flat-patch method are calculated on their shared pair-valid support, which can be slightly broader than the three-model intersection. Filter type, exposure and gain of the old captures have not been independently verified; these are historical transfer checks, not controlled new exposures under the December filter configuration.

## Whole-scene common-pixel median NDVI

| Capture | Common coverage | Old Macbeth + raw IR | Old flat_patch_v1 | New native ridge |
|---|---:|---:|---:|---:|
| Nov 7, 2025 leaves / chart | 98.2% | .041 | -.006 | .145 |
| Nov 8 mixed plants | 98.4% | .019 | .356 | .165 |
| Nov 8 fall-color trees | 68.9% | .004 | .388 | .148 |
| Mar 15, 2026 leaves | 98.2% | .280 | .048 | .262 |
| Mar 29 potted plant | 95.0% | .254 | .281 | .333 |
| Apr 4 shrubs | 98.0% | .249 | .568 | .361 |
| Apr 4 lawn | 93.6% | .198 | .822 | .388 |
| Apr 29 potted plant | 98.4% | .433 | .098 | .393 |
| May 2 lawn | 97.9% | .229 | .570 | .318 |

Equal-capture averages of per-capture agreement metrics: new vs old Macbeth RMSE .130, mean bias +.079, Pearson r .727; new vs flat_patch_v1 RMSE .306, bias -.099, Pearson r .587. These are **method-agreement** statistics, not accuracy against a reference, and scene medians include background. The new result is generally between the two alternatives, with scene-dependent deviations, not a constant offset.

## Exploratory checks against matched archived MAPIR imagery

March 15 has a visibly aligned planar leaves/board image (`Vijay_0315_leaves_tif.tif`); independent reflectance-calibration status of that TIFF is **not established**. April 4 lawn has a visually matched MAPIR file from `Reflectance_Calibrated_Images` (`2026_0404_161230_009.tif`); the ArUco marker and separate card positions align reasonably, but parallax and single-marker homography do not guarantee pixel-level grass registration. Compute broad interior ROI medians on common input/model/reference support on the Mira 4×4 tile grid instead of treating every pixel as precise ground truth. ROIs were selected on input and aligned reference imagery, not on the model NDVI outputs. All four leaf and five grass ROIs meet the coverage rule. April overlap is only 30.4% of the Mira frame, March 90.9%.

**March leaf and board medians**

| ROI | MAPIR | Old Macbeth + raw IR | Old flat_patch_v1 | New ridge |
|---|---:|---:|---:|---:|
| Leaf 1 | .676 | .280 | .957 | .421 |
| Leaf 2 | .276 | .126 | .549 | .227 |
| Leaf 3 | .702 | .330 | 1.000 | .520 |
| Leaf 4 | .714 | .330 | 1.000 | .512 |
| Board (nonvegetation) | .033 | .173 | -.134 | .026 |

**RMSE of vegetation ROI medians vs MAPIR** (separate scene checks, not a general validation result):

| Scene | Old Macbeth + raw IR | Old flat_patch_v1 | New ridge |
|---|---:|---:|---:|
| March leaves, four ROIs | .341 | .285 | **.188** |
| April lawn, five ROIs | **.043** | .650 | .226 |

New ridge substantially reduces the flat-patch overestimation in both cases and best matches the March leaf/board contrast. But the older Macbeth diagnostic is closest to the April lawn reference. It is not a generally calibrated NDVI method, and the new matrix is not yet a universally superior NDVI estimator. Flat-patch red clipping produces NDVI near 1 for several vegetation regions, emphasizing the need to test transfer across exposure/illumination rather than trusting panel-only fits. For follow-up, verify DB850 filter identity and recorded exposure/gain, obtain unsaturated calibrated narrowband and MAPIR captures over multiple scenes, and fit/validate with held-out scenes; consider a separate reflectance/NDVI model independent of display color.

## Outputs

- `historical_NDVI_comparison.png` and per-capture `NDVI_comparison.png` images: RGB context, three NDVI methods, and difference map.
- `historical_ndvi_metrics.csv` and `historical_ndvi_report.json`: agreement metrics and coverage; all source paths retained.
- Per-capture `*_NDVI.tiff`, unmasked `*_NDVI.png`, `*_NDVI_common.png`, and `common_mask.tiff`.
- `mar15_leaves/MAPIR_ROI_comparison.png` and `apr04_lawn/MAPIR_ROI_comparison.png`, plus `historical_MAPIR_ROI_check.csv`/`.json`: visually matched MAPIR ROI checks.
