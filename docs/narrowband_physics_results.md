# Narrowband reconstruction — reference recovery and physics-constrained correction

2026-12-24. Follow-up to `narrowband_tile_results.md`, using the same six RAWs and 400 x 350 native CFA tile grid. The aim is to recover more informative single-filter references and test physically constrained spectral correction without changing production processing.

## Reproduce

```powershell
python -m pip install -r experiments/narrowband_reconstruction/requirements.txt
python -m experiments.narrowband_reconstruction.physics_run
python -m experiments.narrowband_reconstruction.physics_run --black-dn 100 --out outputs/experiments/narrowband_reconstruction/physics_v3_black100
python -m experiments.narrowband_reconstruction.physics_run --black-dn 200 --out outputs/experiments/narrowband_reconstruction/physics_v3_black200
python -m pytest tests/test_narrowband_tiles.py tests/test_narrowband_physics.py -q
```

Default output: `outputs/experiments/narrowband_reconstruction/physics_v3/`. Source uses existing CFA/registration/relative panel scale; no RAWs or production calibration were modified. Main products:

- `physics_report.json`: proxy model coefficients, held-out proxy errors, provenance counts, empirical response matrix, candidate coefficients, complete and partial-label CV results.
- `physics_metrics.csv`: comparable measured-only outer-test metrics.
- `reference_provenance.png`: grayscale reference planes and provenance maps.
- `augmented_reference_R_G_B_IR.tiff`, `reference_provenance_R_G_B_IR.tiff`, `proxy_validation_error_scale.tiff`: linear relative values, per-band provenance and diagnostic proxy error scale. Code 4 values in the reference file are lower bounds, not point measurements.
- `physics_comparison.png`: all-region candidate fits on the common measured reference mask.
- `DB_only_reconstructions.png` and `DB_partial_*_R_G_B_IR.tiff`: candidate DB850-only tile reconstructions, including unvalidated areas where no reference is available. Black areas represent masked input or invalid NDVI; these are not claims of zero reflectance.

## 1. Alternative CFA photosite reference recovery

Each narrowband reference was analyzed independently in its native CFA tile coordinates. Alternative classes were calibrated to the nominal photosite using robust positive affine fits, with spatial blocks reserved for validation/testing. All spectral model ROIs (with a guard band) and the physical target are excluded from the proxy-fit blocks. A bright-range-specific model (gain, affine or offset-adjusted) was selected using validation blocks only. This improved held-out estimates of bright but still unsaturated nominal measurements (>=80% of the conservative saturation threshold):

| Band | Global calibration high-signal RMSE (DN) | Bright-specific RMSE (DN) | Bright evaluation tiles (bright-specific) |
|---|---:|---:|---:|
| R630 | 234 | 152 | 2164 |
| G532 | 482 | 189 | 1552 |
| B450 | Inadequate high-signal data | Not accepted | 0 |
| IR850 | No relevant clipping | Not required | 0 |

The bright-specific red/green test bias remains -112/-82 DN. This test simulates masking an observable nominal class; it cannot validate an actually clipped intensity. Alternative class predictions combine using validation-error weights, reject excessive disagreement, and distinguish predictor values within calibration support from extrapolation. Critically, an estimate below its censored nominal tile's observed mean does not become a point reference: if compatible within uncertainty it is retained only as a lower bound; otherwise excluded. The observed high code is a conservative approximate bound, given the suspected plateau near 3510 DN.

Aligned provenance counts (140,000 tile positions per band):

| Band | Direct measurement | Supported proxy | Extrapolated proxy | Censor-limited bound | Invalid |
|---|---:|---:|---:|---:|---:|
| R | 92,174 | 118 | 469 | 2,014 | 45,225 |
| G | 73,702 | 847 | 402 | 19,977 | 45,072 |
| B | 78,095 | 0 | 0 | 0 | 61,905 |
| IR | 128,572 | 0 | 0 | 0 | 11,428 |

Joint DB850 + all four reference coverage: 33.31% direct, 33.40% with supported proxies (129 additional complete tiles), 33.42% including extrapolation (19 more), and 36.38% if lower bounds are included. An earlier permissive bright proxy run appeared to add ~21,000 green estimates; most failed the censor-bound check. The final main experiment explicitly marks those lower-bound-limited tiles rather than inflating its ground truth. A separate sensitivity calculation deliberately treats those anchors as points, but it is **not** scientific validation; the partial-label model below uses the defensible one-sided censoring loss.

## 2. Spectral models

The prior within-filter ratios still show roughly unit response of all four CFA classes at 850 nm. A second matrix estimated from bright calibration-only blocks (not from scene model ROIs) has condition number 6.72 at assumed zero black DN. It is a useful diagnostic but not a calibrated broadband DB850 mixing matrix. Different visible filter bandwidths and illumination/material spectra violate literal 4-band mixing assumptions.

Compare four families:

1. Independent gains (baseline).
2. Full regularized 4 x 4 affine correction, alpha 0.01.
3. Sign-constrained IR subtraction: each visible output has its own positive gain, subtracts IR with a nonnegative fitted coefficient, and has a fitted offset. IR output subtracts nonnegative contributions from R/G/B. Regularized constrained least squares, alpha 0.001 or 0.01.
4. Physical forward approximation with positive column gains applied to the measured narrowband response matrix, fitted sensor offsets, and regularized inversion. This is more restrictive and not assumed exact for DB850.

In addition to complete-case fits, fit each output separately using its own measured channel where all DB850 inputs are usable. This does not require the other three references to be valid. The partial-label model also supports in-range proxy points weighted 0.5 relative to direct measurements and censored lower bounds with a one-sided squared hinge loss `max(0, bound-prediction)^2`; the latter cannot drive the estimate downward to the bound. Groups are weighted to avoid domination by the largest regions. No point target is fabricated for missing or extrapolated channels. For the all-region partial measured fit this uses 1,786 R, 1,461 G, 1,787 B and 1,787 IR regional samples, versus complete-case intersections. In the partial censored IR fit, 273 green and one red lower bounds enter the loss; all remained violated at the selected soft weight, so the censor constraints do not establish that recovered bright intensities are accurate. This is an important residual limitation.

## 3. Evaluation on identical measured-only outer ROIs

All models use the same eight outer held-out regions and 1,398 directly measured test tiles. Coefficients never see the held-out ROI. Model settings are fixed comparisons chosen after the previous exploratory experiment; the current one-scene results are not independent validation or a new blind hyperparameter selection. Metrics are mean of per-region RMSEs on the provisional relative panel scale (black offset assumption 0 DN).

| Model | Training | R RMSE | G RMSE | B RMSE | IR RMSE | RGB RMSE | NDVI RMSE | Pooled NDVI RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gains only | Complete direct | .081 | .023 | .032 | .073 | .053 | .190 | .224 |
| 4 x 4 ridge | Complete direct | .058 | .027 | .022 | .095 | .042 | .161 | .246 |
| IR subtraction | Complete direct | .060 | .025 | .024 | .087 | .042 | .158 | .227 |
| Response-matrix inverse | Complete direct | .076 | .033 | .028 | .091 | .052 | .246 | .386 |
| IR subtraction | Partial direct | .061 | .028 | .022 | .080 | .042 | .138 | .199 |
| 4 x 4 ridge | Partial direct | .053 | .029 | .022 | .086 | .039 | .139 | .215 |
| IR subtraction | Partial + proxy + censor loss | .061 | .027 | .022 | .080 | .042 | .138 | .199 |
| 4 x 4 ridge | Partial + proxy + censor loss | .053 | .028 | .022 | .086 | .039 | .139 | .215 |

The complete-case-supported proxy fit gave no measurable improvement; there were too few useful complete four-band additions within the predeclared ROIs. Treating all lower bounds as point targets superficially improves some scores, but is invalid as a truth definition. The scientifically useful improvement is instead retaining existing partially observed channel measurements. Censor-limited inequalities and supported proxies add little beyond partial direct measurements in this scene. The partial direct IR subtraction reduces region-average NDVI RMSE about 27% and pooled NDVI RMSE about 11% relative to the earlier complete-case gains baseline; RGB RMSE falls about 21%. It does not improve green or NIR individually over the baseline. Partial direct ridge has lower RGB and R errors, whereas constrained subtraction has better NIR and pooled NDVI errors. Neither wins all three endpoints.

Sensitivity to assumed uniform black DN (composite equal-weight score over region-mean spectral, RGB and NDVI errors, lower better):

| Training/model | 0 DN | 100 DN | 200 DN |
|---|---:|---:|---:|
| Complete gains | .0983 | .1045 | .1121 |
| Complete ridge | .0843 | .0910 | .0993 |
| Complete IR subtraction | .0828 | .0892 | .0969 |
| Partial direct ridge | .0751 | .0816 | .0897 |
| Partial direct IR subtraction | .0758 | .0822 | .0900 |

The comparison is qualitatively stable over these assumed (not measured) black offsets.

## 4. Recommended frozen experimental candidates

Retain both **partial direct** models for full-resolution exploratory comparison. For example, the all-region partial direct IR model assumes input DN divided by 3500 after 0 DN black subtraction, with `x=(R_m,G_m,B_m,IR_m)`. Its fitted approximate formulas are:

```text
R = 0.9280 * (R_m - 0.9195 * IR_m) + 0.0412
G = 0.2591 * (G_m - 0.2346 * IR_m) + 0.0131
B = 0.3345 * (B_m - 0.7370 * IR_m) + 0.0506
IR = 1.0001 * IR_m - 0.1465 * R_m - 0.0637 * G_m + 0.0654
```

Use exact matrices and intercepts in `physics_report.json`, not rounded values, for reproducibility. Coefficients describe an effective regression under this scene's spectral/illumination conditions; they do not measure intrinsic sensor sensitivity. Do not use them to replace `flat_patch_v1`. Full-resolution next steps on the same data: compare openRGB-IR/Malvar (IRC zero), scalar IRC sweep, and frozen partial direct constrained/ridge corrections with alternative interpolation, evaluating only reference-supported spatial regions. The DB850-only renderings are experimental outputs, not verified recovered channels outside the reference mask.

New and prior narrowband unit tests: 13 passed. The experiment uses optional SciPy for constrained least squares; production dependencies/configuration are unchanged.
