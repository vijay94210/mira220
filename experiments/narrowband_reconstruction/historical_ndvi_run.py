"""Apply frozen old/new models to representative pre-June-2026 captures.

Old Macbeth CCM was not an NDVI model. Its diagnostic NDVI uses CCM-corrected
red and uncorrected IR on the same DN scale. The actual previous NDVI baseline
is flat_patch_v1. Never refit any of the three models on these captures.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from mira220 import DEFAULT_ISP_CONFIG_PATH, DEFAULT_MODEL_PATH, DEFAULT_OPENRGBIR_REPO
from mira220.correction import apply_model, load_yaml
from mira220.imaging import normalize_sensor, ndvi_false_color
from mira220.openrgbir import run_openrgbir
from .tile_run import ROOT, tiles, preview, write_json
from .fullres_run import native_interpolate, apply_frozen, ndvi_linear, support_mask


ARCHIVE = Path(r"C:\Users\jayal\OneDrive\unearthed\mira220")
CCM_REPO = Path(r"C:\Users\jayal\git\rgbir-calibration")
NAMES = ("macbeth_ccm", "flat_patch_v1", "native_ridge")


def selected_captures(isp_repo, archive):
    # Selection based on content and date, not on corrected NDVI results.
    prefix = "1600x1400_Bit12_RGB-IR_RGB-IRMod(GRIG)_"
    return [
        ("nov07_leaves", isp_repo / "calibration_leaves_1_2025-11-07_16_14_56.raw"),
        ("nov08_mixedplants", isp_repo / "mixedplants_2025-11-08_14_59_58.raw"),
        ("nov08_trees", isp_repo / "trees_fallcolor_rajas_2025-11-08_14_56_26.raw"),
        ("mar15_leaves", isp_repo / "2026-03-15_13_50_00.raw"),
        ("mar29_potted", archive / "20260329" / (prefix + "2026-03-29_15_57_50.raw")),
        ("apr04_shrubs", archive / "20260404/april4-3.raw"),
        ("apr04_lawn", archive / "20260404/april4-loc-3.raw"),
        ("apr29_potted", archive / "20260429/arducam" / (prefix + "2026-04-29_19_54_23.raw")),
        ("may02_lawn", archive / "20260502/arducam" / (prefix + "2026-05-02_19_44_31.raw")),
    ]


def old_ccm_cube(rgb_dn, ir_dn, matrix):
    """Apply old row-vector CCM to IRC=.5 visible measurements.

    The fit used percentile-scaled Macbeth detector RGB; a common linear
    scale cancels from NDVI, so apply CCM in DN/4095 units to BOTH visible
    and raw IR. No display normalization, quantization or clipping of the
    corrected red. Negative red is undefined for diagnostic NDVI.
    """
    rgb = rgb_dn.astype(np.float32) / 4095.
    ir = ir_dn.astype(np.float32) / 4095.
    return np.dstack((rgb @ np.asarray(matrix, np.float32), ir))


def difference_metrics(a, b, mask):
    """Agreement only, not error against independent ground truth."""
    aa, bb = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if len(aa) < 2:
        return {"n": len(aa), "mean_bias": None, "rmse": None, "mae": None, "pearson": None}
    d = bb - aa
    corr = np.corrcoef(aa, bb)[0, 1] if aa.std() > 0 and bb.std() > 0 else np.nan
    return {"n": len(aa), "mean_bias": float(d.mean()), "rmse": float(np.sqrt(np.mean(d*d))),
            "mae": float(np.mean(np.abs(d))), "pearson": float(corr) if np.isfinite(corr) else None}


def map_preview(ndvi, mask=None):
    ok = np.isfinite(ndvi)
    if mask is not None:
        ok &= mask
    out = ndvi_false_color(np.nan_to_num(ndvi), -.2, .7)
    out[~ok] = 128
    return out


def run(isp_repo, archive, ccm_repo, physics_report, output, captures=None,
        dataset_prefix="historical", dataset_title="Historical pre-June 2026 captures"):
    output.mkdir(parents=True, exist_ok=True)
    old_path = ccm_repo / "reports/macbeth_four_frame_ccm_fit.json"
    old_ccm = np.asarray(json.loads(old_path.read_text())["matrix_3x3"])
    old_isp_cfg = ccm_repo / "configs/measurement_rgbir_ccm_awb_off.yaml"
    old_isp_settings = load_yaml(old_isp_cfg)
    if old_isp_settings["irc"]["cut_coef"] != .5:
        raise ValueError("Historical CCM requires the original IRC cut 0.5")
    flat = load_yaml(DEFAULT_MODEL_PATH)
    physics = json.loads(physics_report.read_text())
    model = physics["partial_label_evaluation"]["candidate_models_all_regions"]["partial_measured"]["ridge_4x4"]
    clip, black, scale = physics["clip_dn"], physics["black_dn"], physics["input_scale_dn"]
    results = []; failures = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    if captures is None:
        captures = selected_captures(isp_repo, archive)
    fig, axs = plt.subplots(len(captures), 5, figsize=(12, 2.5 * len(captures)), layout="constrained")
    titles = ["Scene (new RGB preview)", "Old Macbeth CCM + raw IR", "Old flat_patch_v1 NDVI", "New native CFA + ridge", "New − old flat NDVI"]
    for a, title in zip(axs[0], titles): a.set_title(title, fontsize=9)
    for j, (label, path) in enumerate(captures):
        try:
            dest = output / label
            dest.mkdir(exist_ok=True)
            raw = np.fromfile(path, dtype="<u2").reshape(1400, 1600)
            _, tile_valid, _ = tiles(raw, clip, black)
            safe = support_mask(raw, clip, black)
            native = native_interpolate(raw, black) / scale
            new = apply_frozen(native, model["A"], model["b"])
            del native
            rgb_dn, ir_dn = run_openrgbir(path, dest / "ccm_isp", isp_repo, old_isp_cfg)
            ccm = old_ccm_cube(rgb_dn, ir_dn, old_ccm)
            del rgb_dn, ir_dn
            rgb_dn, ir_dn = run_openrgbir(path, dest / "flat_isp", isp_repo, DEFAULT_ISP_CONFIG_PATH)
            rm, gm, nm = apply_model(normalize_sensor(rgb_dn), normalize_sensor(ir_dn), flat)
            del rgb_dn, ir_dn
            previous = np.dstack((rm, gm, np.zeros_like(rm), nm))
            del rm, gm, nm
            cubes = dict(zip(NAMES, (ccm, previous, new)))
            n = {k: ndvi_linear(v) for k, v in cubes.items()}
            common = safe & np.logical_and.reduce([np.isfinite(a) for a in n.values()])
            pair_flat = safe & np.isfinite(n["flat_patch_v1"]) & np.isfinite(n["native_ridge"])
            pair_old = safe & np.isfinite(n["macbeth_ccm"]) & np.isfinite(n["native_ridge"])
            row = {"capture": label, "path": str(path), "raw_clipped_photosite_fraction": float((raw >= clip).mean()),
                   "strict_tile_invalid_fraction": float((~tile_valid.all(-1)).mean()),
                   "input_supported_fraction": float(safe.mean()), "common_three_model_fraction": float(common.mean()),
                   "raw_dn_percentiles": np.percentile(raw, [1, 50, 99, 99.9]).tolist(), "models": {},
                   "new_vs_flat_all_pair_valid": difference_metrics(n["flat_patch_v1"], n["native_ridge"], pair_flat),
                   "new_vs_ccm_all_pair_valid": difference_metrics(n["macbeth_ccm"], n["native_ridge"], pair_old),
                   "new_vs_flat_common": difference_metrics(n["flat_patch_v1"], n["native_ridge"], common),
                   "new_vs_ccm_common": difference_metrics(n["macbeth_ccm"], n["native_ridge"], common)}
            for k, a in n.items():
                row["models"][k] = {"valid_fraction_of_input_supported": float((safe & np.isfinite(a)).sum() / max(safe.sum(), 1)),
                                     "common_mean_ndvi": float(a[common].mean()) if common.any() else None,
                                     "common_median_ndvi": float(np.median(a[common])) if common.any() else None,
                                     "common_fraction_above_0p3": float((a[common] > .3).mean()) if common.any() else None}
                tifffile.imwrite(dest / f"{k}_NDVI.tiff", a, photometric="minisblack")
                Image.fromarray(map_preview(a)).save(dest / f"{k}_NDVI.png")
                Image.fromarray(map_preview(a, common)).save(dest / f"{k}_NDVI_common.png")
            tifffile.imwrite(dest / "common_mask.tiff", common.astype(np.uint8), photometric="minisblack")
            tifffile.imwrite(dest / "input_supported_mask.tiff", safe.astype(np.uint8), photometric="minisblack")
            # Match per-scene intensity display, not quantitative scaling.
            vis = new[..., :3]; exposure = max(float(np.percentile(vis[safe], 99)) if safe.any() else 1., .05)
            view = preview(new / exposure, np.ones_like(safe))
            Image.fromarray(view).save(dest / "scene_RGB_preview.png")
            diff = np.where(pair_flat, n["native_ridge"] - n["flat_patch_v1"], np.nan)
            tifffile.imwrite(dest / "new_minus_old_flat_NDVI.tiff", diff.astype(np.float32), photometric="minisblack")
            d = np.ma.masked_invalid(diff)
            cmap = plt.colormaps["coolwarm"].copy(); cmap.set_bad("#808080")
            delta_image = np.round(cmap(np.clip((d + .4) / .8, 0, 1))[..., :3] * 255).astype(np.uint8)
            Image.fromarray(delta_image).save(dest / "new_minus_old_flat_NDVI.png")
            local, a = plt.subplots(1, 5, figsize=(15, 3.5), layout="constrained")
            for axis, title, im in zip(a[:4], titles[:4], [view, *[map_preview(n[k], common) for k in NAMES]]):
                axis.imshow(im); axis.set_title(title, fontsize=9); axis.axis("off")
            h = a[4].imshow(d, cmap=cmap, vmin=-.4, vmax=.4); a[4].set_title(titles[4], fontsize=9); a[4].axis("off")
            local.colorbar(h, ax=a[4], shrink=.75); local.suptitle(f"{label} | shared input/model-valid NDVI, gray = excluded")
            local.savefig(dest / "NDVI_comparison.png", dpi=125); plt.close(local)
            for axis, im in zip(axs[j, :4], [view, *[map_preview(n[k], common) for k in NAMES]]): axis.imshow(im)
            axs[j, 4].imshow(d, cmap=cmap, vmin=-.4, vmax=.4)
            axs[j, 0].set_ylabel(label, fontsize=9)
            for axis in axs[j]: axis.set_xticks([]); axis.set_yticks([])
            results.append(row)
            print("FINISHED", label, "common", round(common.mean(), 3), "medians", {k: round(v["common_median_ndvi"], 3) if v["common_median_ndvi"] is not None else None for k,v in row["models"].items()}, flush=True)
            write_json(output / f"{dataset_prefix}_ndvi_report.json", {"results": results, "failures": failures})
        except (OSError, ValueError, RuntimeError, __import__("subprocess").CalledProcessError) as exc:
            failures.append({"capture": label, "path": str(path), "error": str(exc)})
            print("FAILED", label, str(exc), flush=True)
            for a in axs[j]: a.axis("off")
            axs[j, 0].text(.1, .5, f"{label}: unavailable", transform=axs[j, 0].transAxes)
    fig.suptitle(f"{dataset_title} — NDVI display range −0.2 to +0.7; differences ±0.4; gray excluded", fontsize=12)
    fig.savefig(output / f"{dataset_prefix}_NDVI_comparison.png", dpi=150); plt.close(fig)
    with (output / f"{dataset_prefix}_ndvi_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["capture", "common_coverage", "median_old_ccm", "median_old_flat", "median_new_ridge", "new_minus_flat_bias", "new_flat_rmse", "new_flat_correlation", "new_minus_ccm_bias", "new_ccm_rmse", "new_ccm_correlation", "old_ccm_valid_fraction_supported"])
        for row in results:
            m = row["models"]; a,b = row["new_vs_flat_common"], row["new_vs_ccm_common"]
            writer.writerow([row["capture"], row["common_three_model_fraction"], *[m[k]["common_median_ndvi"] for k in NAMES], a["mean_bias"],a["rmse"],a["pearson"],b["mean_bias"],b["rmse"],b["pearson"],m["macbeth_ccm"]["valid_fraction_of_input_supported"]])
    write_json(output / f"{dataset_prefix}_ndvi_report.json", {"results": results, "failures": failures,
               "old_ccm": str(old_path), "old_isp": str(old_isp_cfg), "old_ndvi_baseline": str(DEFAULT_MODEL_PATH), "new_model": str(physics_report),
               "limitations": "Frozen models, no fit on historical scenes. Old Macbeth CCM red plus uncorrected IR is an exploratory NDVI construction, not the previously validated NDVI baseline. Historical filters/exposure/gain not verified. Comparisons on common support are agreement metrics, not accuracy; no independent gold reference used here."})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--isp-repo", type=Path, default=DEFAULT_OPENRGBIR_REPO)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--ccm-repo", type=Path, default=CCM_REPO)
    p.add_argument("--physics-report", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/physics_v3/physics_report.json")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/narrowband_reconstruction/historical_ndvi_v1")
    args = p.parse_args(); run(args.isp_repo, args.archive, args.ccm_repo, args.physics_report, args.out)


if __name__ == "__main__":
    main()
