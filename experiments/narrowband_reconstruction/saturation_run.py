"""Unmasked DB850 display and experimental local saturation recovery.

Run: python -m experiments.narrowband_reconstruction.saturation_run
Frozen physics_v3 models; never modify the RAW or the strict fit/test masks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml

from mira220.imaging import ndvi_false_color
from .tile_run import ROOT, CHANNELS, RAW_PATTERN, tiles, preview, ndvi, write_json


METHODS = ("neighbors_4", "ratio_4", "ratio_12")
TUNE_THRESHOLDS = (2800, 3000)
CHECK_THRESHOLDS = (3200, 3400)
MIN_TEST_TILES = 100


def local_mean(values, mask, sigma):
    """Gaussian average over measured donors only; no missing-value leakage."""
    k = int(6 * sigma + 1)
    def blur(a):
        return cv2.GaussianBlur(a.astype(np.float32), (k, k), sigma,
                                borderType=cv2.BORDER_CONSTANT)
    support = blur(mask)
    numerator = blur(np.where(mask, values, 0))
    mean = np.divide(numerator, support, out=np.zeros_like(support), where=support > 0)
    return mean, support


def recovery_candidate(raw, clip, black, method):
    """Recover only censored contributions to a tile's measured band mean.

    Local same-band interpolation or local cross-band ratios. Ratio donors
    and target predictors must be fully measured. No prediction is fed back
    as a donor; keep the observed mean as a lower-bound proxy. Limit the
    additional signal per clipped photosite to 25% of the screening span.
    This limit is a conservative display heuristic, not a sensor full well.
    """
    cube, valid, phases = tiles(raw, clip, black)
    result = cube.copy()
    provenance = np.zeros(cube.shape, np.uint8)  # 0 invalid at low end
    provenance[valid] = 1  # direct
    kind, sigma_text = method.split("_")
    sigma = int(sigma_text)
    span = clip - black
    for i, channel in enumerate(CHANNELS):
        samples = phases[..., RAW_PATTERN == channel]
        clipped = samples >= clip
        fraction = clipped.mean(-1)
        eligible = (fraction > 0) & (samples > black).all(-1)
        provenance[..., i][eligible] = 2  # clipped, no correction
        if kind == "neighbors":
            estimate, support = local_mean(cube[..., i], valid[..., i], sigma)
            supported = support >= .025
        elif kind == "ratio":
            numerator = np.zeros(cube.shape[:2], np.float32)
            weights = np.zeros_like(numerator)
            for j in range(len(CHANNELS)):
                if i == j:
                    continue
                predictor = cube[..., j]
                predictor_ok = valid[..., j] & (predictor > .1 * span)
                donor = valid[..., i] & predictor_ok
                ratio = np.divide(cube[..., i], predictor, out=np.zeros_like(predictor),
                                  where=donor)
                local_ratio, support = local_mean(ratio, donor, sigma)
                w = np.where(predictor_ok & (support >= .025), support, 0.)
                numerator += w * local_ratio * predictor
                weights += w
            supported = weights > 0
            estimate = np.divide(numerator, weights, out=np.zeros_like(numerator), where=supported)
        else:
            raise ValueError(f"Unknown recovery method: {method}")
        # A tile mean can increase only through the clipped subset of sites.
        # Never discard the actual values of the remaining unsaturated sites.
        delta = np.clip(estimate - cube[..., i], 0, .25 * span * fraction)
        use = eligible & supported & (delta > 1.)
        result[..., i][use] += delta[use]
        provenance[..., i][use] = 3  # estimated upward adjustment, not truth
    return result, provenance


def simulation(raw, real_clip, black, levels):
    truth, real_valid, _ = tiles(raw, real_clip, black)
    results = {}
    for level in levels:
        # Hide the true values in every channel, including potential predictors.
        observed = np.minimum(raw, level)
        baseline, valid, _ = tiles(observed, level, black)
        candidates = {m: recovery_candidate(observed, level, black, m) for m in METHODS}
        scores = {}
        for i, ch in enumerate(CHANNELS):
            mask = real_valid[..., i] & ~valid[..., i]
            scores[ch] = {"n": int(mask.sum())}
            for name, (estimate, provenance) in {"clipped": (baseline, None), **candidates}.items():
                error = (estimate[..., i] - truth[..., i])[mask]
                scores[ch][name] = {
                    "rmse_dn": float(np.sqrt(np.mean(error**2))) if len(error) else None,
                    "bias_dn": float(np.mean(error)) if len(error) else None,
                    "adjusted_tiles": int((mask & (provenance[..., i] == 3)).sum()) if provenance is not None else 0,
                }
        results[str(level)] = scores
    return results


def choose_methods(scores, tune=TUNE_THRESHOLDS, checks=CHECK_THRESHOLDS):
    """Require improvement at each sufficiently populated simulated threshold.

    Tests are same-scene stress tests, not independent validation. A channel
    without at least 100 targets in both tuning levels and the first check
    is left unrecovered. Require >=2% RMSE improvement at every eligible level.
    """
    selected = {}
    for ch in CHANNELS:
        data = {t: scores[str(t)][ch] for t in (*tune, *checks)}
        if any(data[t]["n"] < MIN_TEST_TILES for t in (*tune, checks[0])):
            selected[ch] = "clipped"
            continue
        def ratio(t, method):
            base = data[t]["clipped"]["rmse_dn"]
            return data[t][method]["rmse_dn"] / base if base else np.inf
        # Tune first, then screen the chosen method; don't switch on the checks.
        winner = min(METHODS, key=lambda m: np.mean([ratio(t, m) for t in tune]))
        eligible_levels = [t for t in (*tune, *checks) if data[t]["n"] >= MIN_TEST_TILES]
        selected[ch] = winner if all(ratio(t, winner) <= .98 for t in eligible_levels) else "clipped"
    return selected


def run(cfg, raw_file, physics_report, out):
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(physics_report.read_text())
    black, clip = float(report["black_dn"]), float(report["clip_dn"])
    raw = np.fromfile(raw_file, dtype="<u2").reshape(cfg["raw_shape"])
    measured, valid, phases = tiles(raw, clip, black)
    scores = simulation(raw, clip, black, (*TUNE_THRESHOLDS, *CHECK_THRESHOLDS))
    selected = choose_methods(scores)
    recovered = measured.copy()
    provenance = np.where(valid, 1, 0).astype(np.uint8)
    candidates = {m: recovery_candidate(raw, clip, black, m) for m in METHODS}
    for i, ch in enumerate(CHANNELS):
        method = selected[ch]
        samples = phases[..., RAW_PATTERN == ch]
        clipped = (samples >= clip).any(-1)
        provenance[..., i][clipped & (samples > black).all(-1)] = 2
        if method != "clipped":
            image, codes = candidates[method]
            recovered[..., i] = image[..., i]
            provenance[..., i] = codes[..., i]

    strict_mask = valid.all(-1)
    saturation_counts = ((phases >= clip).sum((-1, -2))).astype(np.uint8)
    stats = {"threshold_dn": clip, "black_dn": black, "input_shape": list(raw.shape),
             "strict_invalid_tile_fraction": float((~strict_mask).mean()),
             "any_clipped_tile_fraction": float((saturation_counts > 0).mean()),
             "simulation": scores, "selected_methods": selected,
             "provenance_counts": {ch: {str(k): int((provenance[..., i] == k).sum()) for k in range(4)}
                                   for i, ch in enumerate(CHANNELS)},
             "provenance_labels": {"0": "low-end invalid", "1": "direct", "2": "clipped, no correction", "3": "estimated upward adjustment"},
             "provenance_warning": "Code 3 is an unvalidated approximation, not a recovered measurement. Code 2 retains the observed clipped signal. No fit/test masks or coefficients changed."}
    write_json(out / "saturation_report.json", stats)
    tifffile.imwrite(out / "DB_input_band_provenance.tiff", provenance, photometric="minisblack")
    tifffile.imwrite(out / "DB_strict_input_mask.tiff", strict_mask.astype(np.uint8), photometric="minisblack")
    tifffile.imwrite(out / "DB_saturated_photosites_per_tile.tiff", saturation_counts, photometric="minisblack")
    tifffile.imwrite(out / "DB_input_recovery_adjustment_DN.tiff", recovered - measured, photometric="minisblack")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from PIL import Image
    whole = np.ones(strict_mask.shape, bool)
    models = report["partial_label_evaluation"]["candidate_models_all_regions"]["partial_measured"]
    for method in ("IR_subtract", "ridge_4x4"):
        model = models[method]
        scale = float(report["input_scale_dn"])
        direct = measured.astype(float) / scale @ np.asarray(model["A"]) + np.asarray(model["b"])
        repaired = recovered.astype(float) / scale @ np.asarray(model["A"]) + np.asarray(model["b"])
        for suffix, cube in (("unmasked", direct), ("experimental_recovery", repaired)):
            tifffile.imwrite(out / f"{method}_{suffix}_R_G_B_IR.tiff", cube.astype(np.float32), photometric="minisblack")
            Image.fromarray(preview(cube, whole)).save(out / f"{method}_{suffix}_RGB.png")
        fig, ax = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for i, (title, cube, mask) in enumerate((("Strict mask (original)", direct, strict_mask),
                                                ("Unmasked, clipped input", direct, whole),
                                                ("Experimental local recovery", repaired, whole))):
            ax[0, i].imshow(preview(cube, mask)); ax[0, i].set_title(title)
            n = ndvi_false_color(ndvi(cube), -.2, .7)
            invalid = (cube[..., 0] < 0) | (cube[..., 3] < 0) | ((cube[..., 0] + cube[..., 3]) <= .02)
            n[invalid] = 128  # undefined NDVI is gray, distinct from missing RGB
            n[~mask] = 0
            ax[1, i].imshow(n); ax[1, i].set_title("NDVI (gray = undefined)")
            for a in ax[:, i]:
                a.axis("off")
        fig.suptitle(f"DB850: {method} | all unmasked values over clipped inputs are exploratory")
        fig.savefig(out / f"{method}_comparison.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    cm = ListedColormap(["#333333", "#dddddd", "#e15759", "#f2b134"])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4)
    for i, ch in enumerate(CHANNELS):
        a = ax.ravel()[i]
        m = a.imshow(provenance[..., i], cmap=cm, norm=norm)
        a.set_title(f"{ch}: {selected[ch]}")
    count_img = ax[1, 1].imshow(saturation_counts, cmap="magma", vmin=0, vmax=16)
    ax[1, 1].set_title("Clipped photosites / 4×4 tile")
    fig.colorbar(count_img, ax=ax[1, 1], shrink=.65)
    ax[1, 2].imshow(saturation_counts > 0, cmap="gray", vmin=0, vmax=1)
    ax[1, 2].set_title("Any clipping (white)")
    for a in ax.ravel():
        a.axis("off")
    fig.colorbar(m, ax=ax, ticks=[0, 1, 2, 3], orientation="horizontal", shrink=.65,
                 label="0 invalid | 1 direct | 2 clipped/unrecovered | 3 estimated")
    fig.suptitle(f"DB850 saturation and recovery provenance — screening threshold {clip:.0f} DN")
    fig.savefig(out / "saturation_map.png", dpi=150); plt.close(fig)
    print("Output:", out)
    print("Selected:", selected)
    print("Clipped tiles:", stats["any_clipped_tile_fraction"])
    for level, by_ch in scores.items():
        print("Simulation", level)
        for ch, row in by_ch.items():
            print(ch, row["n"], {m: round(row[m]["rmse_dn"], 1) if row[m]["rmse_dn"] is not None else None for m in ("clipped", *METHODS)})
    print("Provenance:", stats["provenance_counts"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("tile_config.yaml"))
    p.add_argument("--raw-dir", type=Path, default=Path(r"C:\Users\jayal\droid-data\raw"))
    p.add_argument("--physics-report", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/physics_v3/physics_report.json")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/saturation_v1")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    run(cfg, args.raw_dir / cfg["captures"]["DB"], args.physics_report, args.out)


if __name__ == "__main__":
    main()
