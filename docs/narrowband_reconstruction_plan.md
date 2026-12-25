# Mira220 narrowband reference reconstruction experiment

Status: experiment design; no production calibration changes. 2026-12-24.

## 1. Objective and hypothesis

Recover operational 450, 532, 630 and 850 nm reference images from one Mira220 RAW captured through the existing MidOpt DB850 filter. Compare spectral reconstruction, RGB appearance, and NDVI with equal importance. The hypothesis is that a physically informed four-channel correction and suitable demosaicing will improve held-out agreement relative to the current openRGB-IR baseline.

This is a **narrowband-reference reconstruction** experiment, not an absolute spectral reflectance validation. Each filtered reference integrates scene radiance, filter transmission, lens transmission, sensor response and the illumination spectrum. DB850 integrates a much broader visible band. Four narrowband images do not span every possible material spectrum; generalization must be demonstrated, not assumed.

## 2. Dataset and acquisition

Input directory: `C:\Users\jayal\droid-data\raw` (or `$MIRA220_DATA_ROOT/raw`). Use an explicit manifest; do not process unrelated RAWs found in this directory. All six files are 4,480,000 bytes: 1600 x 1400 unpacked uint16, nominal 12-bit.

| Capture role | Exact filename | MidOpt filter | Useful range (nm) | FWHM (nm) |
|---|---|---|---|---|
| Blue reference | `blue filter leaves. raw.raw` | BN450-S14A | 435–465 | 45 |
| Green reference | `green filter leaves. raw.raw` | BN532-S14A | 525–550 | 55 |
| Red reference | `red filter leaves. raw.raw` | BN630-S14A | 625–645 | 45 |
| NIR reference | `ir filter leaves. raw.raw` | BN850-S14A | 840–865 | 52 |
| Primary reconstruction input | `ir filter leaves DB850-S14A. raw.raw` | DB850-S14A | 405–645; 835–875 | 250; 50 |
| Control | `no filter leaves. raw.raw` | None | Sensor/lens dependent | N/A |

Manufacturer specifications (typical, not measurements of these particular filters): [BN450](https://midopt.com/filters/bn450/), [BN532](https://midopt.com/filters/bn532/), [BN630](https://midopt.com/filters/bn630/), [BN850](https://midopt.com/filters/bn850/), [DB850](https://midopt.com/filters/db850/). Preserve dated datasheet/transmission data exports and use the entire transmission curve for any quantitative spectral model rather than treating useful range as a rectangular passband.

Confirmed acquisition details: identical exposure and gain settings; outdoors; camera and leaves approximately stationary; ArUco marker and four-panel calibration target visible; DB850 is the original DROID filter. File timestamps span about 37 minutes. Verify marker ID 830 and actual patch layout rather than assuming detection succeeds. No measured per-filter illumination spectrum or narrowband-certified reflectance reference has been provided.

### Preliminary RAW inventory (read-only)

| Capture | Overall median DN | Maximum DN | Fraction >= 3500 DN |
|---|---:|---:|---:|
| BN450 | 449 | 3521 | 0.26% |
| BN532 | 861 | 3528 | 11.10% |
| BN630 | 377 | 3524 | 0.40% |
| BN850 | 365 | 2216 | 0.00% |
| DB850 | 1067 | 3529 | 7.83% |
| No filter | 2968 | 3530 | 39.82% |

All frames have zero values at or above 4095 DN. Five nevertheless show a high-DN concentration around 3510–3520, suggesting an effective clipping limit below 4095. These preliminary percentages are screening statistics over all photosites, **not** confirmed saturated fractions. Characterize the plateau and derive a conservative per-phase mask before fitting. The no-filter control may have too little usable data in some channels for a fair comparison.

## 3. Phase A — characterize the sensor RAW and ensure measurement validity

1. Record file names, sizes, SHA-256 hashes, settings, timestamp, filter curves, pipeline revisions, input orientation and data format. Validate image dimensions, little-endian loading and CFA phase.
2. Work in the linear DN domain. Inspect black offsets, noise, per-phase histograms, upper-code plateaus, exposure and gain consistency, and clipped/near-clipped fraction per CFA class and patch. Use a dark frame if one exists and is applicable; otherwise report the black-level strategy as an assumption and test sensitivity. Do not interpret the minimum scene DN as a measured dark level. Do not silently clip corrected values until metrics have been calculated.
3. Resolve the 4 x 4 CFA in stored RAW coordinates and ISP coordinates using the existing openRGB-IR implementation and narrowband measurements. RAW phase histograms strongly change across filters; the local ISP mirrors RAW before debayer and mirrors the output afterward. Verify the known transform with synthetic CFA tests and real target images; never rotate or warp a mosaic as if it were an ordinary monochrome frame.
4. Compute 16-phase statistics (including the multiple green and NIR positions), then group verified phase labels into R, G, B and NIR. Retain their separate noise and clipping diagnostics. The existing `rgbir-calibration/src/windows_pipeline/mira220_cfa.py` is a useful candidate mapping, not proof that its orientation is correct for these captures.
5. Create normalized sparse planes and a 400 x 350 native 4 x 4 tile grid of channel means, with per-channel valid-count masks. Tile results isolate spectral separation from high-resolution interpolation and are the primary early diagnostic; optionally coarsen for robust patch measurements.

Gate A: validated phase mapping; known or explicitly assumed black level; saturation and invalid masks; usable extent and SNR quantified in every required reference and input. If clipping or low SNR destroys coverage of a region, exclude it and report it, rather than reconstructing a claimed ground truth there.

## 4. Phase B — registration and radiometric normalization

Use DB850 as the master coordinate system. Build a monochrome detection preview from each capture with contrast stretching for detection only; do not use that preview for quantitative analysis. Reuse `detect_marker`, `patch_polygons`, and target geometry in `mira220/imaging.py` and `config/targets/aruco830_flat_patches.yaml`. The expected marker is ArUco 830, `DICT_4X4_1000`.

- Detect the marker in every capture, construct a homography to DB850, validate the visible marker/patch corners on overlays and calculate residual displacement at independent target/scene features. A homography exactly fits its four input corners, so corner reprojection alone is not independent quality evidence. Compare a similarity or affine transform if perspective is unnecessary. Apply transforms to extracted/reconstructed planes or tile maps, not directly to the CFA mosaic.
- Inspect vegetation edges and other landmarks for wind, parallax, focus, chromatic magnification, and shadow changes. A planar marker does not guarantee nonplanar leaves align. Mask moved or uncertain areas, boundaries and invalid interpolation. Use patch/tile or regional comparisons where pixel correspondences are unreliable. Save valid overlap, source saturation, and motion masks.
- Measure P1–P4 in each capture and CFA phase in native coordinates using inset ROIs. Report means, medians, robust spread, valid counts and signal ratios. Confirm actual target geometry. Detect saturation, shadow or specular changes. Outdoor illumination over 37 minutes is a key uncertainty despite identical exposure settings.
- Evaluate three reference definitions on the same valid scene: (i) black-corrected linear DN with common sensor-scale normalization; (ii) per-filter relative reflectance using the four panels to account for filter throughput/illumination and offset where supported; (iii) optional absolute scale only if band-specific panel reflectance is measured/available. Fit a robust gain or gain+offset against valid target patches with residuals; reject poorly constrained corrections. Record normalization coefficients. Do not independently auto-stretch references to compare quantitative errors.
- The existing `config/targets/aruco830_patch_reference.yaml` gives MapIR R/G/IR values, but no blue and not certified reflectance at the four narrowband wavelengths. These may provide a cross-check or provisional relative anchors only. An approximately spectrally flat panel can define a provisional shared scale, labeled as such; its spectral flatness is an assumption, not established by MapIR values alone. Use the same reference scaling for every candidate. Do not use the evaluation scene annotations or narrowband images during deployment-time inference; a visible calibration panel can be an optional documented inference input, independent of unavailable references.

Gate B: registered overlays accepted, panel measurements and normalization coefficients reported, valid common comparison masks and ROI definitions frozen. Report which narrowband captures cannot be confidently aligned or normalized.

## 5. Phase C — reference creation and crosstalk characterization

For each narrowband capture, create the reference from the corresponding native CFA pixel class first, preserving independent observed samples. Estimate the responses of every CFA phase to the same optical band from nonsaturated uniform ROIs and tiles. Define a 4 x 4 empirical response matrix L, rows = physical R/G/B/NIR photosites, columns = BN630/BN532/BN450/BN850; use within-capture phase ratios to reduce illumination sensitivity. Report robust slope, offset, relative sensitivity, number of valid sites, uncertainty across panels/ROIs, singular values, rank and condition number. Also retain the full 16 x 4 diagnostics.

Use a same-filter single-plane reference with the native nominal photosites as the primary independent comparison. As a secondary reference, equalize other nonsaturated photosite phases to the nominal class using ratios estimated on uniform areas, then combine valid samples into a higher-resolution monochromatic image. Do not assume other phases provide useful SNR in every band; omit weak or clipped phases. Compare both reference methods on retained nominal-phase samples and report edge/texture artifacts. For DN errors use known reference scale; for NDVI use common calibrated red/NIR reflectance scale, not independent DN normalization.

The narrowband response matrix represents the filtered sensitivity to the actual scene. It is an initial diagnostic, not a directly validated DB850 mixing matrix: the broadband visible contribution of DB850 depends on the full spectrum between narrowbands. An approximate forward model `y = A x + e` (y: DB850 photosite vector, x: operational reference vector) must be fit or checked on the aligned scene. A wider spectral response model may be built later using known sensor/lens/filter spectral curves and independent representative spectra. Quantify identifiability using SVD, noise amplification, residuals, and uncertainty. Do not divide a narrowband image by its nominal FWHM as a substitute for actual spectroradiometric calibration.

## 6. Phase D — reconstruction algorithms (controlled ablation)

All candidates use only DB850 at inference, except the separately labeled no-filter control. Keep training and test definitions, masks, reference scale and demosaicing comparisons fixed. Fit coefficients on training regions only using float linear data. No test-region white balance, arbitrary per-channel rescaling, or visual contrast matching for quantitative metrics.

| ID | Algorithm | Purpose |
|---|---|---|
| D0 | Current openRGB-IR with `config/isp/zero_cut.yaml` (IRC 0, AWB/CCM disabled, Malvar) | Existing linear processing comparator; export RGB and IR before production reflectance correction. Also report production `flat_patch_v1` R/G/IR as a separate NDVI comparator, not a four-channel model. |
| D1 | Same demosaic, tune IRC cut on training/validation regions only | Isolate existing IR subtraction. |
| D2 | Native four-plane independent interpolation, no mixing correction | Demosaic-only comparator. |
| D3 | Regularized 4 x 4 linear map from four demosaiced DB850 channels to four references, with/without intercept | Least-complex joint spectral recovery. |
| D4 | Tile-domain four-channel spectral mixing correction followed by full-resolution reconstruction | Isolate effect of correction order and reduce cross-channel interpolation artifacts. Evaluate at native 400 x 350 grid first. Correct mixed coarse samples, interpolate corrected low-resolution estimates or use them to guide refinement of full-resolution sparse planes. |
| D5 | Independent versus green-guided versus alternative edge-aware demosaic with same spectral correction | Assess spatial fidelity without forcing NIR or red edges to follow green. Reuse prior experimental algorithms as candidates only after verifying CFA orientation. |
| D6 | Low-order regularized residual model only if D3–D5 show systematic held-out error | Test limited nonlinearity; require improvement across spatial folds, not just training. |

For D3 and D4, compare direct multi-output ridge regression with forward-matrix estimation and regularized inversion. Standardize training features without using test statistics; retain physical units and convert coefficients back to deployment scale. Test whether a diagonal gains-only model is sufficient before claiming crosstalk unmixing. Report coefficient signs, singular values, noise amplification, clipping rate and condition number. An ill-conditioned inverse must be regularized or rejected. Compare D3 and D4 both on the same tile grid and full-resolution overlap where possible. Never claim corrected high-resolution pixels have four independently observed sensor measurements.

Fit the no-filter control separately on the same spatial split and same references; test on the intersection of valid masks with DB850. Also report coverage independently because no-filter clipping is severe. This control asks whether the optical filter improves recoverability, not whether no-filter pixels are a radiometric truth.

## 7. Phase E — evaluation and decision rules

Create reproducible predefined spatial ROIs of leaves, background and target; group spatially and use a deterministic train/validation/test split (proposal 60/20/20). Blocks must be large enough to prevent neighboring pixels or the same edge from leaking between splits; reserve a guard band based on maximum interpolation/registration support. Keep normalization panels separate from scene validation; report their fitting residuals as calibration evidence, not independent test accuracy. Hold out one or more visually distinct leaves/materials when possible. With one scene, this is a proof of concept only, even with spatially held-out blocks. Repeat with independent filter sets and scenes, ideally repeated same-exposure captures, fixed illumination or rapid filter switching, dark/flat-field data, and spectrally characterized panels.

**Spectral recovery:** per-channel RMSE, MAE, bias, correlation, slope/intercept, and normalized RMSE (state denominator); valid pixel/ROI counts; percentile residuals; scatter/hexbin plots, spatial error maps, panel/leaf regional means and uncertainty. Evaluate before output clipping; also report physically clipped fraction for reflectance products. Report tile metrics and matched-reference full-resolution metrics separately. Bootstrap spatial blocks or independent ROIs, not individual correlated pixels.

**NDVI:** calculate `(NIR850 - R630) / (NIR850 + R630)` after common radiometric scaling. Exclude tiny denominators, clipping, and invalid reference areas; report RMSE, MAE, bias, correlation and false-color differences on shared scale. Label this the 630/850 narrowband NDVI reference (not necessarily the same band-integrated NDVI as MapIR). If useful, report existing DROID `flat_patch_v1` NDVI as a secondary cross-system comparator with its wavelength/scale caveats.

**RGB:** form RGB images from recovered and reference R630/G532/B450 using the same fixed display mapping, linear-to-display transfer and panel-derived white balance (if available); show paired crops, channel images, and structural similarity at matching spatial resolution. Narrowband RGB is only an operational appearance reference, not CIE color truth. Evaluate colorimetric accuracy separately using a suitable ColorChecker or spectral reference under known illumination when such data exist; do not report absolute Delta E from arbitrary narrowband RGB.

**Model selection:** identify nondominated models across all three endpoints. Prefer smallest model and stable coefficients if gain over baseline is not consistent; present any tradeoffs between channel, NDVI and visible fidelity instead of optimizing only one endpoint. Numerical acceptance limits are not set by the user; establish them after exploratory baseline and before independent validation, rather than choosing post hoc criteria. Require identical masks or separately report coverage whenever methods discard different pixels. Freeze selected method and coefficients before testing new scenes.

## 8. Proposed implementation and deliverables

Keep production `mira220 process` and `flat_patch_v1` unchanged. Experiment source under `experiments/narrowband_reconstruction/`; no RAW duplication and no generated images or large arrays committed to Git.

| Component (proposed) | Responsibility |
|---|---|
| `config.yaml` | Exact six-file manifest, filter metadata, CFA convention, calibration target, saturation policy and experiment options |
| `characterize.py` | RAW validation, phase histograms, masks, clipping diagnostics, spectral sensitivity matrix |
| `references.py` | Reference extraction, registration, panel measurements and normalization |
| `reconstruct.py` | Baselines, regularized correction, demosaic alternatives, model serialization |
| `validate.py` | Fixed spatial splits, metrics, uncertainty, comparisons and reports |
| `run.py` | Staged orchestration: characterize → references → fit → evaluate; record provenance and deterministic seed |
| `tests/` | Synthetic CFA/orientation, saturation tests, masks, known linear mixing recovery, no leakage, normalization and alignment tests |

Reuse `mira220/openrgbir.py`, `imaging.py`, and relevant comparison/metric helpers. Treat the local openRGB-IR checkout as an external pinned dependency (observed HEAD `b5329ec`; record actual revision and dirty state at run time). Experimental code from `rgbir-calibration` may be ported selectively, with tests, not wholesale.

Proposed output root: `$MIRA220_DATA_ROOT/outputs/experiments/narrowband_reconstruction/<run-id>/` (default data root `C:\Users\jayal\droid-data`).

- `manifest.json`, `effective_config.yaml`, `raw_qc.csv`, phase histograms and clipping masks.
- `alignment/`: marker/target overlays, transforms, registration QA, common valid/motion masks.
- `references/`: linear float32 TIFFs of the four reference bands, calibration patch report, RGB/RGN/NDVI previews, reference uncertainty/coverage.
- `models/`: empirical 4 x 4 and 16 x 4 response matrices, fitted coefficients, hyperparameters and condition diagnostics.
- `evaluation/`: unchanged holdout split, per-model reference vs recovered preview panels, per-band metrics, NDVI comparison, error maps, RGB comparisons, control results, model tradeoff table.
- `report.md`: findings, limitations, recommended algorithm, next acquisition and validation requirements.

## 9. Execution priorities and stop points

1. **QC and references first.** Verify effective saturation, CFA phase, ArUco detection and outdoor normalization. Inspect overlays and reference products before fitting.
2. **Spectral fit at tile scale.** Quantify crosstalk and separability. If the four inputs are too ill-conditioned, reduce scope or collect better calibration data rather than claiming recovery.
3. **Full-resolution reconstruction.** Compare IRC tuning, 4 x 4 correction and alternative demosaicing with fixed validation splits.
4. **Report all three endpoints.** Quantify improvements, coverage and tradeoffs, and use the no-filter control where data remain usable.
5. **Acquire independent data.** Mark current results exploratory, and validate frozen coefficients under different materials and lighting before promoting a new production model.

Outstanding details that would improve absolute validation, but do not block exploratory processing: dark-frame availability, panel reflectance versus wavelength (particularly blue), and measured filter transmission curves for the particular units. Until available, use explicitly labeled relative calibration and test sensitivity to assumptions.
