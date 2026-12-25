# MidOpt filter normalization review

2026-12-24. Typical manufacturer data, not measured transmission of the user's specific S14A units. No RAW files or production model coefficients modified.

## Sources

- MidOpt product specifications: https://midopt.com/filters/bn450/ ; https://midopt.com/filters/bn532/ ; https://midopt.com/filters/bn630/ ; https://midopt.com/filters/bn850/ ; https://midopt.com/filters/db850/
- MidOpt typical transmission data (numeric tables sampled at 10 nm): https://midopt.com/wp-content/uploads/specs/filters/BN450_Transmission_MidOpt.pdf ; https://midopt.com/wp-content/uploads/specs/filters/BN532_Transmission_MidOpt.pdf ; https://midopt.com/wp-content/uploads/specs/filters/BN630_Transmission_MidOpt.pdf ; https://midopt.com/wp-content/uploads/specs/filters/BN850_Transmission_MidOpt.pdf ; https://midopt.com/wp-content/uploads/specs/filters/DB850_Transmission_MidOpt.pdf . BN450 includes 200–1100 nm; other files 350–1100 nm. The extracted numeric data are in `experiments/narrowband_reconstruction/filter_characteristics/midopt_typical_transmission.csv`.
- Mira220 DS000642 v9-00 (2025-09-26), Fig. 1 and Table 5: https://look.ams-osram.com/m/7591efdbe4af32dc/original/Mira220-1-2-7-2-2-MP-NIR-enhanced-global-shutter-image-sensor.pdf#page=11 . Approximate nominal photosite QE in the analysis script is manually read from the plot, not measured camera QE or precise vendor numeric data.
- MAPIR Survey3 RGN red/green/NIR spectral peaks 660/550/850 nm: https://www.mapir.camera/pages/how-to-choose-a-survey3-camera-model . Red and green spectrum width listed as 15 nm, NIR width listed with a mistaken unit on the page; not used here.

## Specifications and numeric analysis

| Filter | Useful range, nm | Nominal FWHM, nm | Min peak transmission | Integr. passband centroid, nm | DB/BN throughput in same window (filter only) |
|---|---|---:|---:|---:|---:|
| BN450 | 435–465 | 45 | 90% | 450.7 | 1.675 |
| BN532 | 525–550 | 55 | 85% | 540.0 | 1.693 |
| BN630 | 625–645 | 45 | 85% | 631.8 | 1.826 |
| BN850 | 840–865 | 52 | 85% | 849.6 | 1.265 |
| DB850 | 405–645; 835–875 | 250; 50 | 90% | — | — |

Integration windows (analytical convention, not physical hard cutoffs): B 400–490, G 490–580, R 580–700, IR 780–930 nm. Results are trapezoidal integrals of linearly interpolated typical transmission, assuming flat incident photon spectral density and no sensor weighting for the last column. Actual scene response also depends on illumination, sample reflectance, sensor spectral response, lens, polarization and incidence angle. Use these numbers to understand differences, not as new reflectance gains. BN850 has a similar width to DB850's NIR lobe, but a different shape and area.

**Critical findings:**

- BN630 typical transmission at 630/660/850 nm = 88.92/23.92/1.35%; DB850 = 94.02/19.05/91.74%. MAPIR's narrow red peak at 660 nm is on the declining edge of BOTH Mira red optical bands. This is a material-dependent band mismatch; a scalar gain cannot recover arbitrary 660 nm reflectance from broad red data.
- BN630 transmits 3.29% at 870 nm and 63.14% at 1100 nm. BN532 transmits 8.17% at 1000 nm and 53.76% at 1060 nm. These longwave leaks are important to investigate on the RGB-IR sensor, although QE falls sharply toward 1100 nm. BN850 is much better isolated outside its NIR band. DB850 is broad in the visible, and it has small nonzero leakage outside the two principal lobes.
- Flat-photon, approximate QE-weighted illustration: NIR 700–1100 nm constitutes ~0.94%, 6.15% and 8.18% of nominal BN450, BN532 and BN630 signal respectively for a spectrally neutral object over the modeled 350–1100 nm range. These are NOT measured scene leakage fractions. For red reflectance 5x lower than broadband NIR, the simplified red+NIR calculation gives ~31% NIR contamination in BN630 nominal red measurements. Outdoor solar spectrum, CFA/lens response, filter-unit tolerances and true scene spectra may change this substantially.

## Existing normalization audit

The per-filter dark-panel normalization `reference_gains()` already uses actual filtered DN to anchor the respective channels to common panel reflectance estimates. Constant throughput/exposure/QE scaling is therefore already compensated to first order (assuming linear signal and a truly known neutral panel), so additional multiplication or division by FWHM or peak transmission double-counts the correction. This cannot remove spectral contamination or scene spectral mismatch. Reference values are only provisional: panel anchors were taken from previous MAPIR measurements, not direct wavelength-resolved reflectance. Bright panels were clipped; green uses a P4 proxy, and P3's extrapolated green estimate .442 is far from the target .314. Unknown black DN/exposure and illumination changes remain important. P4-only normalization would change R, G, B, IR scale by factors 1.0436, 1.0000, 1.1123, 1.0636 compared to the current fit, corresponding to just a 1.0192x relative IR/red change.

## Fixed sensitivity checks, not calibration

Assume panel-normalized R=(1-f)*true_R + f*NIR and NIR unchanged. In this simplified scenario NDVI_corrected=NDVI/(1-f*(1+NDVI)). Compare predeclared f=0.04 and 0.08, plus the independent P4-only relative gain. These are fixed hypothesis tests on original ridge NDVI, not a recalibration of narrowband references/CCF, and not a claim that a single f represents broadband leakage. Common 7254 blocks (4985 from June 5–6) retained for every hypothesis, versus 7298 originally; 44 excluded by the common physical-range criterion.

| Sensitivity | Combined RMSE | Combined bias | Combined slope | June 5–6 RMSE |
|---|---:|---:|---:|---:|
| Current | .1109 | -.0468 | .4224 | .1112 |
| P4-only gains | .1077 | -.0386 | .4197 | .1068 |
| Hypothetical 4% leakage | .1035 | -.0260 | .4524 | .1015 |
| Hypothetical 8% leakage | .1004 | -.0026 | .4870 | .0944 |

Pearson correlation is approximately unchanged (~.685 overall). Lower bias is encouraging but the slope remains below 1, and matching a single repeated scene does not establish the leakage fraction. No production correction made. The two fixed leakage levels are hypotheses, not selected by fitting to the reference.

## Recommendation

1. Preserve current panel-normalized gain method; obtain true spectrally characterized panels, dark frames and verified exposure settings. Use several unsaturated panels in each single-filter capture; acquire all filters rapidly with same geometry and known exposures. Avoid any global bandwidth-only correction.
2. Measure/validate the single-filter responses using a monochromator or a few known narrowband LEDs, especially BN630/BN532 over 800–1100 nm; obtain measured lot curves and the lens/CFA response. Test an additional appropriate NIR-blocking shortpass behind the visible reference filters to isolate the red/green reference from longwave leakage; characterize its transmission, do not add it to DB850.
3. Model each filter measurement as the integral of photon flux times sample reflectance, optical transmission and channel QE. Build a regularized mixing model with measured/simulated spectral basis and compare against the current ridge. Include exposure normalization and per-band reflectance calibration before fitting. Use the present 4–8% sensitivity only to prioritize investigation, never as a universal correction.
4. If the target is MAPIR-compatible NDVI, acquire a narrow 660 nm reference in addition to 630 nm and evaluate whether DB850 supports that band sufficiently. Consider a dual-band filter that preserves stronger 660 nm transmission in a future optical experiment (preserve broad visible band if RGB is required). A new filter is not required for the current exploratory analysis, but calibrate against true 660/850 targets on multiple independent vegetation scenes before claiming MAPIR equivalence.

## Reproduce

```powershell
python -m experiments.narrowband_reconstruction.filter_spectral_analysis
python -m experiments.narrowband_reconstruction.filter_leakage_sensitivity
```

Outputs in `outputs/experiments/narrowband_reconstruction/filter_characteristics/`: `midopt_filter_transmission.png`, `filter_integrals.csv`, `filter_characteristics_report.json`, `red_leakage_sensitivity.json`.
