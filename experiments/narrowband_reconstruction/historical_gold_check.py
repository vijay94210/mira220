"""Exploratory MAPIR checks on two visually matched pre-June captures.

ROI interiors were selected from marker-aligned input imagery (not NDVI).
March TIFF reflectance calibration provenance is unknown. April TIFF is from
Reflectance_Calibrated_Images; single-marker registration cannot establish
pixel-accurate grass alignment, so compare broad ROI medians, not pixels.
"""
from pathlib import Path
import csv

import cv2
import numpy as np
import tifffile

from mira220 import DEFAULT_OPENRGBIR_REPO
from .historical_ndvi_run import ARCHIVE, NAMES, selected_captures, map_preview
from .tile_run import ROOT, tiles, detect, write_json


CASES = {
    "mar15_leaves": {
        "gold": ARCHIVE / "20250315/Vijay_0315_leaves_tif.tif",
        "status": "Archived MAPIR TIFF; reflectance calibration provenance not verified",
        "rois": [("leaf_1", 87, 213, 6), ("leaf_2", 126, 214, 7),
                 ("leaf_3", 181, 214, 9), ("leaf_4", 239, 213, 7),
                 ("board", 170, 275, 12)],
    },
    "apr04_lawn": {
        "gold": ARCHIVE / "20260404/tiff16/Reflectance_Calibrated_Images/2026_0404_161230_009.tif",
        "status": "MAPIR reflectance-calibrated TIFF; broad grass ROI matching only",
        "rois": [("grass_1", 230, 145, 12), ("grass_2", 300, 100, 12),
                 ("grass_3", 350, 145, 12), ("grass_4", 350, 220, 12),
                 ("grass_5", 230, 250, 12)],
    },
}


def run(out):
    paths = dict(selected_captures(DEFAULT_OPENRGBIR_REPO, ARCHIVE))
    report = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    for name, case in CASES.items():
        dest = out / name
        raw = np.fromfile(paths[name], dtype="<u2").reshape(1400, 1600)
        c, _, _ = tiles(raw, 3500, 0)
        marker, *_ = detect(c, 830)
        gold = tifffile.imread(case["gold"]).astype(np.float32) / 65535.
        g = cv2.resize(gold, (1333, 1000), interpolation=cv2.INTER_AREA)
        gmarker, *_ = detect(g, 830)
        H = cv2.getPerspectiveTransform(gmarker, marker)
        aligned = cv2.warpPerspective(g, H, (400, 350))
        overlap = cv2.warpPerspective(np.ones(g.shape[:2], np.float32), H, (400, 350)) >= .999
        nr, red = aligned[..., 2], aligned[..., 0]
        den = nr + red
        gold_n = np.divide(nr - red, den, out=np.full(den.shape, np.nan, np.float32), where=overlap & (den > .02))
        common = tifffile.imread(dest / "common_mask.tiff").astype(bool).reshape(350, 4, 400, 4).all((1, 3))
        common &= np.isfinite(gold_n)
        vals = {}
        for k in NAMES:
            n = tifffile.imread(dest / f"{k}_NDVI.tiff")
            vals[k] = n.reshape(350, 4, 400, 4).mean((1, 3))
            common &= np.isfinite(vals[k])
        yy, xx = np.indices(common.shape)
        rows = []
        roimasks = {}
        for label, x, y, r in case["rois"]:
            m = (xx-x)**2 + (yy-y)**2 <= r*r
            roimasks[label] = m
            visible = m & common
            row = {"roi": label, "center_tile_xy": [x, y], "radius_tiles": r,
                   "valid_tiles": int(visible.sum()), "valid_fraction": float(visible.sum()/m.sum())}
            if visible.sum() >= 20 and visible.sum() >= .5*m.sum():
                row["MAPIR"] = float(np.median(gold_n[visible]))
                for k in NAMES: row[k] = float(np.median(vals[k][visible]))
            rows.append(row)
        valid = [r for r in rows if "MAPIR" in r]
        veg = [r for r in valid if r["roi"] != "board"]
        rmse = {k: float(np.sqrt(np.mean([(r[k]-r["MAPIR"])**2 for r in veg]))) if veg else None for k in NAMES}
        report[name] = {"reference": str(case["gold"]), "status": case["status"], "roi_medians": rows,
                        "vegetation_roi_median_rmse_vs_mapir": rmse, "gold_overlap_fraction": float(overlap.mean())}
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained")
        vis = np.clip(c[..., :3] / max(np.percentile(c[..., :3], 99), 1), 0, 1)**.45
        ims = [vis, map_preview(gold_n, common), *[map_preview(vals[k], common) for k in NAMES]]
        titles = ["Mira / ROI positions", "MAPIR NDVI", "Old Macbeth + raw IR", "Old flat_patch_v1", "New native ridge"]
        for a, im, title in zip(axes, ims, titles):
            a.imshow(im); a.set_title(title, fontsize=10); a.axis("off")
            for label, x, y, r in case["rois"]:
                a.add_patch(Circle((x, y), r, fill=False, edgecolor="white", lw=.8))
                if a is axes[0]: a.text(x, y-r-3, label, fontsize=7, ha="center", color="white")
        fig.suptitle(f"{name}: exploratory reference ROI comparison (gray = excluded)")
        fig.savefig(dest / "MAPIR_ROI_comparison.png", dpi=150); plt.close(fig)
        print(name, "ROI RMSE", rmse, "rows", rows, flush=True)
    write_json(out / "historical_MAPIR_ROI_check.json", report)
    with (out / "historical_MAPIR_ROI_check.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["capture", "roi", "n_valid_tiles", "valid_fraction", "MAPIR", *NAMES])
        for name, case in report.items():
            for row in case["roi_medians"]:
                w.writerow([name, row["roi"], row["valid_tiles"], row["valid_fraction"], row.get("MAPIR"), *[row.get(k) for k in NAMES]])


if __name__ == "__main__":
    run(ROOT / "outputs/experiments/narrowband_reconstruction/historical_ndvi_v1")
