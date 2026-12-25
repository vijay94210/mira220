"""Full-resolution DB850 experiment, preserving quantitative and display paths.

Run: python -m experiments.narrowband_reconstruction.fullres_run
Requires the existing local openRGB-IR checkout. No production edits.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml
from PIL import Image

from mira220 import DEFAULT_OPENRGBIR_REPO
from mira220.imaging import patch_polygons, ndvi_false_color
from mira220.openrgbir import run_openrgbir
from .tile_run import (ROOT, CHANNELS, RAW_PATTERN, tiles, detect, roi_masks,
                       polygon_mask, preview, write_json)
from .physics_run import fit_partial_channel, summarize_predictions


IRC_CUTS = (0., .25, .5, .75, 1.)
FROZEN_METHODS = ("IR_subtract", "ridge_4x4")
SUPPORT_RADIUS = 6  # RAW pixel margin, covering interpolation and IRC neighbors


def native_interpolate(raw, black=0.):
    """Direct CFA-aware tent interpolation, independent for R/G/B/IR.

    Positive same-class weights over +/-3 RAW pixels, with a normalized
    denominator at boundaries. Retain every directly measured photosite.
    No synthetic Bayer conversion or cross-channel interpolation; no
    replacement of clipped measurements.
    """
    raw = raw.astype(np.float32) - black
    h, w = raw.shape
    if h % 4 or w % 4:
        raise ValueError("RAW shape must contain complete CFA tiles")
    kernel = np.array([1, 2, 3, 4, 3, 2, 1], np.float32)
    result = np.empty((h, w, 4), np.float32)
    for i, ch in enumerate(CHANNELS):
        mask = np.tile(RAW_PATTERN == ch, (h // 4, w // 4))
        weights = cv2.sepFilter2D(mask.astype(np.float32), -1, kernel, kernel,
                                  borderType=cv2.BORDER_CONSTANT)
        numerator = cv2.sepFilter2D(np.where(mask, raw, 0.), -1, kernel, kernel,
                                    borderType=cv2.BORDER_CONSTANT)
        if np.any(weights == 0):
            raise RuntimeError(f"Missing interpolation support for {ch}")
        result[..., i] = np.where(mask, raw, numerator / weights)
    return result


def tile_average(cube):
    h, w, c = cube.shape
    if h % 4 or w % 4:
        raise ValueError("Expected a complete CFA tile grid")
    return cube.reshape(h // 4, 4, w // 4, 4, c).mean((1, 3))


def support_mask(raw, clip, black, radius=SUPPORT_RADIUS):
    observed = (raw < clip) & (raw > black)
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
    # Any clipped/low site within a possible demosaic neighborhood excludes
    # the output from scientific scoring. Borders are deliberately excluded.
    return cv2.erode(observed.astype(np.uint8), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def reduce_support(full_mask):
    h, w = full_mask.shape
    return full_mask.reshape(h // 4, 4, w // 4, 4).all((1, 3))


def repeat_tiles(mask):
    return mask.repeat(4, axis=0).repeat(4, axis=1)


def fold_partial(tile_x, db_valid, reference, codes, regions, excluded, method):
    """Reproduce frozen partial-direct training with one ROI excluded."""
    A = np.zeros((4, 4)); b = np.zeros(4)
    for j in range(4):
        xx, yy, ww = [], [], []
        for name, r in regions.items():
            if name == excluded:
                continue
            m = r & db_valid & (codes[..., j] == 1)
            n = int(m.sum())
            if n < 10:
                continue
            xx.append(tile_x[m]); yy.append(reference[..., j][m]); ww.append(np.full(n, 1. / n))
        x, y, w = np.concatenate(xx), np.concatenate(yy), np.concatenate(ww)
        A[:, j], b[j], _ = fit_partial_channel(x, y, np.ones(len(y), np.uint8), w, j,
                                                method, .001 if method == "IR_subtract" else .01)
    return A, b


def fold_gains(x, safe, reference, codes, regions, excluded):
    """Independent gains after scalar IRC, fitted on direct partial labels."""
    gains = []
    for i in range(4):
        numerator = denominator = 0.
        for name, r in regions.items():
            if name == excluded:
                continue
            m = r & safe & (codes[..., i] == 1)
            if m.sum() < 10:
                continue
            a = x[..., i][m].astype(float); y = reference[..., i][m].astype(float)
            numerator += (a * y).mean(); denominator += (a * a).mean()
        if denominator <= 1e-12:
            raise RuntimeError(f"No calibration support for {CHANNELS[i]}")
        gains.append(max(numerator / denominator, 0.))
    return np.asarray(gains)


def apply_frozen(x, A, b):
    return x.astype(np.float32, copy=False) @ np.asarray(A, np.float32) + np.asarray(b, np.float32)


def evaluate(x, reference, test_masks, fold_models):
    return summarize_predictions([(reference[m], apply_frozen(x[m], *fold_models[name]))
                                  for name, m in test_masks.items()])


def display_rgb(linear, panel_mask, support, contrast=False):
    """Display-only P4 neutralization and a soft highlight shoulder + sRGB.

    P4 is provisionally assumed spectrally neutral; its actual blue-band
    reflectance is unknown. Map it to nominal 0.25 linear RGB. Never mutate
    scientific linear arrays or change NDVI.
    """
    usable = panel_mask & support
    if usable.sum() < 100 or usable.sum() < .5 * panel_mask.sum():
        raise RuntimeError("Insufficient unsaturated P4 display white-balance support")
    med = np.median(linear[..., :3][usable], axis=0)
    if np.any(~np.isfinite(med)) or np.any(med <= .001):
        raise RuntimeError("P4 has invalid reconstructed visible channel median")
    gains = .25 / med
    exposed = np.maximum(linear[..., :3] * gains, 0.)
    def shoulder(x):
        return np.where(x <= .75, x, .75 + .25 * (-np.expm1(-np.maximum(x - .75, 0.) / .25)))
    tone_details = {"tone": "soft shoulder at 0.75, then sRGB transfer"}
    if contrast:
        # Luminance-only contrast stretch: derive endpoints from input-safe
        # pixels, then scale all three channels together to preserve chromaticity.
        # The P4 patch remains neutral, but no longer fixed at 0.25 displayed
        # luminance. This is an explicitly nonquantitative display variant.
        luma = exposed @ np.array([.2126, .7152, .0722], np.float32)
        low, high = np.percentile(luma[support], [1., 99.])
        if high - low < .001:
            raise RuntimeError("Insufficient supported luminance range for contrast stretch")
        mapped = shoulder(np.maximum(.01 + .74 * (luma - low) / (high - low), 0.))
        gain = np.divide(mapped, luma, out=np.zeros_like(mapped), where=luma > 1e-8)
        tone = exposed * gain[..., None]
        # Shared highlight compression when a channel exceeds the display gamut.
        tone /= np.maximum(tone.max(-1, keepdims=True), 1.)
        tone_details = {"tone": "supported luma P1-P99 mapped to 0.01-0.75; soft shoulder; shared gamut scale; sRGB",
                        "luma_p1_p99": [low, high]}
    else:
        tone = shoulder(exposed)
    srgb = np.where(tone <= .0031308, 12.92 * tone, 1.055 * tone ** (1. / 2.4) - .055)
    return np.round(np.clip(srgb, 0, 1) * 255).astype(np.uint8), {
        "reference": "P4, assumed neutral for visualization only", "p4_usable_pixels": int(usable.sum()),
        "linear_median_before": med, "combined_display_gains": gains,
        "P4_target_before_tone": [.25, .25, .25], **tone_details}


def ndvi_linear(cube):
    red, ir = cube[..., 0], cube[..., 3]
    den = red + ir
    ok = np.isfinite(den) & (red >= 0) & (ir >= 0) & (den > .02)
    return np.divide(ir - red, den, out=np.full(red.shape, np.nan, np.float32), where=ok)


def openrgbir_cube(raw_path, repo, out, cut, base_config):
    label = f"irc_{cut:g}".replace(".", "p")
    settings = yaml.safe_load(base_config.read_text())
    # Match the experimental physics model's zero black offset; no default
    # production BLC, gains, AWB, gamma or CCM before frozen model application.
    settings["module_enable_status"]["blc"] = False
    settings["blc"] = dict(bl_r=0, bl_gr=0, bl_gb=0, bl_b=0, alpha=0, beta=0)
    settings["irc"]["cut_coef"] = float(cut)
    directory = out / "isp_runs" / label
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.yaml"
    config_path.write_text(yaml.safe_dump(settings, sort_keys=False))
    rgb, ir = run_openrgbir(raw_path, directory, repo, config_path)
    if rgb.shape != (*ir.shape, 3):
        raise ValueError(f"Unexpected ISP output shapes {rgb.shape}, {ir.shape}")
    return np.dstack((rgb, ir)).astype(np.float32)


def save_product(out, label, cube, panel_mask, full_support):
    rgb, info = display_rgb(cube, panel_mask, full_support)
    contrast, contrast_info = display_rgb(cube, panel_mask, full_support, contrast=True)
    Image.fromarray(preview(cube, np.ones(cube.shape[:2], bool))).save(out / f"{label}_RGB_linear_preview.png")
    Image.fromarray(rgb).save(out / f"{label}_RGB.png")
    Image.fromarray(contrast).save(out / f"{label}_RGB_contrast.png")
    n = ndvi_linear(cube)
    n_display = ndvi_false_color(np.nan_to_num(n), -.2, .7)
    n_display[~np.isfinite(n)] = 128
    Image.fromarray(n_display).save(out / f"{label}_NDVI.png")
    tifffile.imwrite(out / f"{label}_R_G_B_IR.tiff", cube.astype(np.float32), photometric="minisblack")
    tifffile.imwrite(out / f"{label}_NDVI.tiff", n, photometric="minisblack")
    tifffile.imwrite(out / f"{label}_NDVI_input_supported.tiff", np.where(full_support, n, np.nan), photometric="minisblack")
    return {**info, "contrast_variant": contrast_info}


def run(cfg, raw_path, previous, out, repo):
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((previous / "physics_report.json").read_text())
    clip, black, scale = report["clip_dn"], report["black_dn"], report["input_scale_dn"]
    if black != 0:
        raise ValueError("This comparison is defined for the frozen zero-black physics model")
    raw = np.fromfile(raw_path, dtype="<u2").reshape(cfg["raw_shape"])
    measured, valid, _ = tiles(raw, clip, black)
    tile_x = measured.astype(float) / scale
    db_valid = valid.all(-1)
    ref = tifffile.imread(previous / "augmented_reference_R_G_B_IR.tiff")
    codes = tifffile.imread(previous / "reference_provenance_R_G_B_IR.tiff")
    regions = roi_masks(db_valid.shape, cfg["regions"])
    full_support = support_mask(raw, clip, black)
    safe = reduce_support(full_support)
    common = safe & (codes == 1).all(-1)
    old_tests = report["evaluation"]["direct_test_regions"]
    counts = {n: int((common & regions[n]).sum()) for n in old_tests}
    test_masks = {n: common & regions[n] for n in old_tests if counts[n] >= 20}
    if len(test_masks) < 4:
        raise RuntimeError("Too few input- and reference-supported regions for comparison")
    tifffile.imwrite(out / "DB_demosaic_input_support.tiff", full_support.astype(np.uint8), photometric="minisblack")
    tifffile.imwrite(out / "common_tile_evaluation_mask.tiff", common.astype(np.uint8), photometric="minisblack")
    Image.fromarray(np.uint8(full_support) * 255).save(out / "DB_demosaic_input_support.png")
    marker, *_ = detect(measured, cfg["marker_id"])
    target = yaml.safe_load((ROOT / cfg["target"]).read_text())
    polygons = patch_polygons(marker, target)
    panel_mask = repeat_tiles(polygon_mask(db_valid.shape, polygons[3]))

    frozen = report["partial_label_evaluation"]["candidate_models_all_regions"]["partial_measured"]
    fold_models = {}
    for method in FROZEN_METHODS:
        A, b = fold_partial(tile_x, db_valid, ref, codes, regions, None, method)
        np.testing.assert_allclose(A, frozen[method]["A"], atol=1e-5)
        np.testing.assert_allclose(b, frozen[method]["b"], atol=1e-5)
        fold_models[method] = {n: fold_partial(tile_x, db_valid, ref, codes, regions, n, method) for n in test_masks}

    scores, display = {}, {}
    for method in FROZEN_METHODS:
        scores[f"tile_{method}"] = evaluate(tile_x, ref, test_masks, fold_models[method])
    def frozen_products(label, x):
        tile = tile_average(x)
        for method in FROZEN_METHODS:
            key = f"{label}_{method}"
            scores[key] = evaluate(tile, ref, test_masks, fold_models[method])
            pred = apply_frozen(x, frozen[method]["A"], frozen[method]["b"])
            display[key] = save_product(out, key, pred, panel_mask, full_support)
        print("Finished", label, flush=True)

    native = native_interpolate(raw, black) / scale
    frozen_products("native", native)
    del native
    scalar_models = {}
    base_cfg = ROOT / "config/isp/zero_cut.yaml"
    best_scalar = None; best_scalar_score = np.inf
    for cut in IRC_CUTS:
        x = openrgbir_cube(raw_path, repo, out, cut, base_cfg) / scale
        if cut == 0:
            frozen_products("malvar", x)
        key = f"scalar_irc_{cut:g}".replace(".", "p")
        tx = tile_average(x)
        gain_folds = {n: (np.diag(fold_gains(tx, safe, ref, codes, regions, n)), np.zeros(4)) for n in test_masks}
        scores[key] = evaluate(tx, ref, test_masks, gain_folds)
        gains = fold_gains(tx, safe, ref, codes, regions, None)
        scalar_models[key] = {"cut": cut, "gains": gains}
        # Keep the best exploratory all-region candidate for rendering. Scores
        # are same-scene comparisons, not an independent selection result.
        if scores[key]["region_mean_score"] < best_scalar_score:
            best_scalar_score = scores[key]["region_mean_score"]
            best_scalar = key
            best_scalar_pred = x * gains.astype(np.float32)
        print("Finished", key, flush=True)
    display[best_scalar] = save_product(out, best_scalar, best_scalar_pred, panel_mask, full_support)
    del best_scalar_pred

    result = {"dimensions": {"width": raw.shape[1], "height": raw.shape[0]},
              "clip_dn": clip, "black_dn": black, "input_scale_dn": scale,
              "input_support_radius_raw_pixels": SUPPORT_RADIUS,
              "full_input_supported_fraction": float(full_support.mean()),
              "common_reference_tile_fraction": float(common.mean()),
              "previous_test_regions": old_tests, "eligible_test_region_counts": counts,
              "test_tiles": sum(int(m.sum()) for m in test_masks.values()),
              "candidate_metrics": scores, "display_settings": display,
              "scalar_models": scalar_models, "best_scalar_exploratory": best_scalar,
              "evaluation_scope": "Original region-held-out models, newly reduced common measured tile support; full-resolution predictions averaged to reference tiles. Scalar gain models exclude held-out ROIs and neighborhood-clipped training tiles. Not independent validation or pixel-resolution ground truth. All-region display renders are not held-out predictions."}
    write_json(out / "fullres_report.json", result)
    with (out / "fullres_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "n_tiles", "n_regions", "R_rmse", "G_rmse", "B_rmse", "IR_rmse", "RGB_rmse", "NDVI_rmse", "pooled_NDVI_rmse", "score"])
        for key, m in scores.items():
            w.writerow([key, m["pooled"]["n"], m["regions"], *m["region_mean_rmse"],
                        m["region_mean_rgb_rmse"], m["region_mean_ndvi_rmse"], m["pooled"]["ndvi_rmse"], m["region_mean_score"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["native_IR_subtract", "malvar_IR_subtract", "native_ridge_4x4", "malvar_ridge_4x4", best_scalar]
    titles = ["Native CFA + IR subtraction", "Malvar + IR subtraction", "Native CFA + ridge", "Malvar + ridge", f"Scalar IRC {scalar_models[best_scalar]['cut']:g} + gains"]
    fig, axes = plt.subplots(2, len(names), figsize=(17, 6), layout="constrained")
    for i, (name, title) in enumerate(zip(names, titles)):
        axes[0, i].imshow(Image.open(out / f"{name}_RGB.png")); axes[0, i].set_title(title, fontsize=10)
        axes[1, i].imshow(Image.open(out / f"{name}_NDVI.png")); axes[1, i].set_title("NDVI (gray = undefined)", fontsize=10)
        for a in axes[:, i]:
            a.axis("off")
    fig.suptitle("DB850 full-resolution reconstructions | RGB: P4 display white balance | NDVI: linear data")
    fig.savefig(out / "fullres_comparison.png", dpi=150); plt.close(fig)

    # Show the actual native-vs-Malvar resolution difference on a leaf target,
    # before/after display tone correction with the same native IR model.
    tile_pred = apply_frozen(tile_x, frozen["IR_subtract"]["A"], frozen["IR_subtract"]["b"])
    tile_rgb, _ = display_rgb(tile_pred, polygon_mask(db_valid.shape, polygons[3]), safe)
    base = Image.fromarray(tile_rgb).resize((raw.shape[1], raw.shape[0]), Image.Resampling.NEAREST)
    crop = (630, 570, 970, 905)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for a, im, title in zip(axes, (base, Image.open(out / "native_IR_subtract_RGB.png"), Image.open(out / "malvar_IR_subtract_RGB.png")),
                            ("400×350 tile baseline", "1600×1400 native CFA", "1600×1400 Malvar")):
        a.imshow(im.crop(crop)); a.set_title(title, fontsize=10); a.axis("off")
    fig.suptitle("Same scene crop, display-white-balanced IR subtraction")
    fig.savefig(out / "resolution_detail.png", dpi=150); plt.close(fig)
    print("Output:", out, "Common evaluation tiles:", result["test_tiles"], flush=True)
    for key, m in scores.items():
        print(key, "RGB", round(m["region_mean_rgb_rmse"], 4), "NDVI", round(m["region_mean_ndvi_rmse"], 4), "score", round(m["region_mean_score"], 4), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("tile_config.yaml"))
    p.add_argument("--raw-dir", type=Path, default=Path(r"C:\Users\jayal\droid-data\raw"))
    p.add_argument("--previous", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/physics_v3")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/fullres_v1")
    p.add_argument("--isp-repo", type=Path, default=DEFAULT_OPENRGBIR_REPO)
    args = p.parse_args(); cfg = yaml.safe_load(args.config.read_text())
    run(cfg, args.raw_dir / cfg["captures"]["DB"], args.previous, args.out, args.isp_repo)


if __name__ == "__main__":
    main()
