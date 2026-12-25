# DB850 saturation handling and unmasked previews

2026-12-24. Follow-up to `narrowband_physics_results.md`. All results use the same DB850 RAW, 400 × 350 native CFA-tile grid, 3500 DN screening threshold, and frozen partial-direct IR subtraction / 4×4 ridge coefficients from `physics_v3`. No RAW, existing evaluation mask, model coefficient, or production processing is changed. The unmasked previews are for visual inspection, not a new accuracy claim.

## Reproduce

```powershell
python -m experiments.narrowband_reconstruction.saturation_run
python -m pytest tests/test_narrowband_saturation.py tests/test_narrowband_tiles.py tests/test_narrowband_physics.py -q
```

Default output: `outputs/experiments/narrowband_reconstruction/saturation_v1/`.

## Why the black areas appeared

24,754 of 140,000 CFA tiles (17.6814%) have at least one photosite at or above the conservative 3500 DN threshold. None fail the zero-DN lower threshold. The previous display masked an entire tile if any of its 16 sites were clipped. The per-class fractions of photosites above threshold are R 1.64%, G 14.35%, B 1.30%, IR 1.16%. In this RAW every tile with clipping in any class also has at least one screened green photosite. The large black area therefore largely reflects the green input channel rather than an RGB output that is actually black.

## Local recovery investigation

Three fixed candidates were compared to simply retaining clipped observed values: Gaussian same-class neighborhood averaging (sigma 4 tiles), and local cross-band ratio estimates (sigma 4 and 12 tiles). Donors must be fully observed in both bands, the predictor must be valid in the destination, and a minimum local support is required. Estimates only increase the censored portion of the affected tile mean and never change direct measurements. An engineering display cap limits the added per-clipped-site signal to 25% of the screening span; it is not an estimate of true sensor full well. No estimated value is reused as a donor. A tile without support retains its observed signal.

Stress tests use synthetic thresholds of 2800 and 3000 DN for candidate selection and 3200 and 3400 DN for subsequent screening. All channels are clipped together before inference, preventing use of the hidden intensities as predictors. Error is measured on originally unclipped tiles newly censored by each artificial threshold, separately per band. The table gives RMSE (DN) of the clipped baseline and the best tuning candidate for G, with all affected test tiles included (including unsupported and unchanged tiles).

| Synthetic threshold | G tiles | Clipped baseline | Local ratio, sigma 12 |
|---|---:|---:|---:|
| 2800 | 26,471 | 387.1 | 230.8 |
| 3000 | 22,667 | 240.4 | 145.5 |
| 3200 | 15,672 | 114.0 | 82.8 |
| 3400 | 5,574 | 18.2 | 34.3 |

Green recovery improves simulated lower-threshold errors but fails near the real screening threshold. Red also fails at 3400, and NIR has too few reference targets for the predefined 100-tile screening minimum. Blue ratio sigma 4 meets the 2% improvement requirement for the adequately populated thresholds (2800–3200); its 3400 DN check has only 65 targets and performs poorly (RMSE 78.9 versus 28.8 DN baseline). It is retained **only as an exploratory display candidate**, not a reliable recovery. It adjusts just 46 real B tiles (0.033% of all tiles). No actual censored green/red/NIR values are replaced. The tests are overlapping same-scene simulations, not independent validation of the clipped data. A method that succeeds at artificial thresholds may still fail beyond actual sensor saturation.

## Output images and interpretation

- `IR_subtract_unmasked_RGB.png`: recommended unmasked visual preview; keeps clipped observed input values, no spatial filling.
- `ridge_4x4_unmasked_RGB.png`: alternative unmasked visual preview with the frozen ridge correction.
- `IR_subtract_comparison.png`, `ridge_4x4_comparison.png`: strict-mask, unmasked, and exploratory local-recovery comparisons including NDVI.
- `saturation_map.png`: per-input-channel measured/clipped/estimated status and clipped photosite count per tile.
- `DB_input_band_provenance.tiff`, `DB_strict_input_mask.tiff`, `DB_saturated_photosites_per_tile.tiff`, `DB_input_recovery_adjustment_DN.tiff`: machine-readable QC.
- `*_R_G_B_IR.tiff`: linear relative reconstruction arrays, including previously masked locations; use the strict input and original reference masks for any quantitative comparison.
- `saturation_report.json`: complete simulated threshold RMSE and bias by band and method, selected exploratory methods, and provenance counts.

Unmasking eliminates missing black tiles in the RGB preview, but cannot restore the lost intensities. The bright target is visibly color-distorted and can show falsely high NDVI because multiple CFA classes clip. Saturation remains the limiting issue, not a color display adjustment. The RGB previews use the previous gamma and relative intensity scaling, with no new white balance or aesthetic tone correction. For the current data, use the unmasked output for inspection, the saturation map for interpretation, and the original strict masks for scoring. For a follow-up capture, reduce exposure/gain or bracket exposures to keep bright regions below the plateau and record exposure/gain and black levels.

18 focused unit tests passed, including five new saturation handling tests.
