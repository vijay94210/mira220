# Full-resolution DB850 reconstruction and display processing

2026-12-24. Follow-up to `narrowband_physics_results.md` and `narrowband_saturation_results.md`. Use the same DB850 RAW, registered narrowband reference tiles, and frozen partial-direct IR subtraction and ridge models. No RAW or production ISP/model configuration is changed.

## Reproduce

```powershell
python -m experiments.narrowband_reconstruction.fullres_run
python -m pytest tests/test_narrowband_fullres.py tests/test_narrowband_saturation.py tests/test_narrowband_tiles.py tests/test_narrowband_physics.py -q
```

Default output: `outputs/experiments/narrowband_reconstruction/fullres_v1/`. Uses the existing local `openRGB-IR` checkout. All outputs are on the original 1600 × 1400 stored RAW grid (2.24 million pixels, versus 140,000 4×4 tiles), not 16 times as many independently measured R/G/B/IR values.

## Demosaicing and correction

Compare the existing openRGB-IR RGB-IR-to-Bayer conversion, nearest-neighbor IR extraction and Malvar demosaic to a direct same-class RGB-IR CFA interpolation. The latter uses a normalized, separable positive 7 × 7 tent kernel with exact preservation of directly measured sites. It does not first synthesize a Bayer mosaic. Both use the observed clipped values in unmasked displays. For comparability, disable openRGB-IR black-level and display processing and use zero raw black DN, dividing all raw-equivalent channels by 3500 as in the frozen model. Apply the exact stored 4 × 4 matrix and offset **after** demosaicing. Additionally compare hardware-style scalar IRC coefficients 0, 0.25, 0.50, 0.75 and 1.00 with independent fitted channel gains. The openRGB-IR scalar IRC internally clips the IR estimate using its configured clip coefficient 1.3; these are not identical to unconstrained per-channel IR subtraction.

For the quantitative evaluation, exclude any pixel within six RAW pixels of a screened, clipped or low-end-invalid photosite and the image border. Require all 16 output positions in a tile to pass this support test and all four aligned narrowband references to be directly measured. This leaves 75.78% of full-resolution input positions supported, 29.75% common four-band reference tiles, and 1,152 usable test tiles across the original eight evaluation ROIs. Use each method's 4 × 4-averaged full-resolution linear predictions on the identical reference tiles. Recompute the previous region-held-out partial-direct training for frozen correction family scores; exact all-region fit matrices are verified against the saved report. Scalar gain fits likewise exclude each held-out ROI, using stricter neighborhood-safe calibration tiles. The original referenced validation is at tile scale only; motion/registration, saturation, provisional radiometric scaling, and single-scene fitting prevent an independent claim of full-resolution spectral accuracy.

## Quantitative comparison

Region-mean RMSE on the existing provisional relative reference scale. Lower is better. All candidates use the same test locations; NDVI is computed from the averaged **linear** channels before display white balance. Region averages weight each region equally; pooled values weight tiles equally.

| Candidate | R | G | B | IR | RGB | Region-mean NDVI | Pooled NDVI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tile IR subtraction | .0606 | .0281 | .0213 | .0803 | .0417 | .1391 | .2079 |
| Tile ridge | .0527 | .0295 | .0218 | .0865 | .0392 | .1387 | .2251 |
| Native CFA + IR subtraction | .0549 | .0279 | .0201 | .0819 | .0386 | .1243 | .2005 |
| **Native CFA + ridge** | .0480 | .0290 | .0204 | .0883 | .0366 | .1222 | .2164 |
| Malvar + IR subtraction | .0565 | .0281 | .0205 | .0806 | .0395 | .1274 | .2023 |
| Malvar + ridge | .0491 | .0292 | .0209 | .0870 | .0373 | .1249 | .2182 |
| Scalar IRC 0 + gains | .0830 | .0243 | .0302 | .0720 | .0538 | .1869 | .1798 |
| Scalar IRC 0.25 + gains | .0781 | .0249 | .0280 | .0720 | .0511 | .1782 | .1751 |
| Scalar IRC 0.50 + gains | .0704 | .0263 | .0252 | .0720 | .0477 | .1643 | .1704 |
| Scalar IRC 0.75 + gains | .0594 | .0364 | .0238 | .0720 | .0447 | .1386 | .1695 |
| Scalar IRC 1 + gains | .0622 | .0604 | .0507 | .0720 | .0610 | .1260 | .1911 |

Native CFA + ridge has the lowest RGB and region-weighted NDVI RMSE and best combined selection score (0.0684) in this same-scene comparison. Relative to its tile baseline on exactly the same mask, RGB error improves about 6.6% and region-mean NDVI error about 11.9%. Native CFA + constrained IR subtraction is comparable and has lower pooled NDVI and IR errors than native ridge. Scalar IRC 0.75 has the lowest pooled NDVI error and scalar gain models have lower IR error, but their RGB errors are worse; scalar IRC 0.75 is the best combined scalar candidate. These different rankings are material: no method is best under every metric. Retain native ridge as the strongest RGB/region-average candidate and constrained IR subtraction as a second candidate rather than replacing `flat_patch_v1` or claiming general superiority.

## White balance and tone

Only P4 provides sufficient unsaturated DB850 calibration panel coverage: 228 tile interiors (3,648 full-resolution pixels) pass the neighborhood input screen. P1/P2/P3 are not eligible. Assume P4 is neutral for display, with its reconstructed median R/G/B mapped to equal 0.25 linear values, followed by a soft highlight shoulder and sRGB transfer. The known target R/G reflectances are nearly equal but independently measured blue reflectance is unavailable; this is not colorimetric calibration. Also generate a contrast-enhanced RGB variant using robust 1st/99th-percentile input-supported luminance mapped to 0.01/0.75, a shared luminance adjustment, highlight compression and sRGB transfer. This retains P4 neutrality, not fixed display brightness. No display adjustments apply to the scientific RGB/IR arrays, scores or NDVI.

The bright ArUco / patch regions still have visible false colors due to sensor clipping. Display enhancement does not recover their actual color. Gray in NDVI previews denotes undefined red+IR combinations, not zero NDVI; input-saturation risk is documented separately in the input support mask. Even the input-supported NDVI array remains an experimental prediction where no independent narrowband reference exists.

## Files

- `native_ridge_4x4_RGB_contrast.png`: strongest same-scene RGB candidate, contrast-enhanced display.
- `native_ridge_4x4_RGB.png`: same candidate, neutral P4 display without contrast stretch.
- `native_IR_subtract_RGB.png`, `malvar_IR_subtract_RGB.png`, `malvar_ridge_4x4_RGB.png`, `scalar_irc_0p75_RGB.png`: alternative display candidates.
- `fullres_comparison.png`: all-region-fit RGB/NDVI preview comparison; `resolution_detail.png`: same leaf crop comparing old tile display and full-resolution alternatives.
- `*_R_G_B_IR.tiff`, `*_NDVI.tiff`, `*_NDVI_input_supported.tiff`: full-resolution float scientific products (no display white balance or tone correction).
- `DB_demosaic_input_support.png` and `.tiff`, `common_tile_evaluation_mask.tiff`: masks for input support and matched reference comparison.
- `fullres_metrics.csv`, `fullres_report.json`: exact results, settings, and display gains. The same-scene reconstruction comparison is exploratory, and none of these images represents a validated sensor reflectance or sRGB-calibrated product.

25 focused tests passed (seven new full-resolution tests). The native-ridge linear RGB/IR and NDVI TIFF SHA-256 hashes were identical before and after enabling the additional contrast display path, confirming that the display processing did not alter either scientific product.

