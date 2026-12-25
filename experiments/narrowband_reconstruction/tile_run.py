"""Exploratory 4x4 tile-resolution reconstruction; independent of production ISP.

Run from repo root: python -m experiments.narrowband_reconstruction.tile_run
Outputs are ignored by Git. Input RAWs are read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml

from mira220.imaging import patch_polygons, ndvi_false_color

CHANNELS = ("R", "G", "B", "IR")
ISP_PATTERN = np.array([["B", "G", "R", "G"], ["G", "IR", "G", "IR"],
                        ["R", "G", "B", "G"], ["G", "IR", "G", "IR"]])
RAW_PATTERN = ISP_PATTERN[:, ::-1].copy()
ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, value):
    def convert(v):
        if isinstance(v, np.ndarray):
            return convert(v.tolist())
        if isinstance(v, np.generic):
            return convert(v.item())
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, dict):
            return {str(k): convert(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [convert(x) for x in v]
        return v
    path.write_text(json.dumps(convert(value), indent=2, allow_nan=False), encoding="utf-8")


def tiles(raw: np.ndarray, clip: float, black: float):
    h, w = raw.shape
    if h % 4 or w % 4:
        raise ValueError("RAW dimensions must be divisible by four")
    phases = raw.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3)
    values, masks = [], []
    for ch in CHANNELS:
        v = phases[..., RAW_PATTERN == ch]
        # Strict mask: do not average a selectively censored tile.
        masks.append(np.all((v < clip) & (v > black), axis=-1))
        values.append(v.mean(axis=-1, dtype=np.float32) - black)
    return np.stack(values, -1), np.stack(masks, -1), phases


def stretch(a):
    l, h = np.percentile(a[np.isfinite(a)], [1, 99])
    return np.uint8(np.clip((a - l) / max(h-l, 1e-6), 0, 1)*255)


def detect(cube, marker_id):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(d, p)
    found = []
    for plane in [cube.mean(-1), *np.moveaxis(cube, -1, 0)]:
        im = cv2.resize(stretch(plane), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for g in (im, cv2.createCLAHE(3, (8, 8)).apply(im)):
            corners, ids, _ = detector.detectMarkers(g)
            if ids is not None and marker_id in ids:
                pts = corners[list(ids.ravel()).index(marker_id)].reshape(4,2)
                found.append((pts+.5)/3-.5)
    if not found:
        raise RuntimeError(f"Marker {marker_id} not found")
    return np.median(found, axis=0).astype(np.float32), len(found), np.std(found, axis=0)


def transform_points(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float32)[None], matrix)[0]


def as_homography(affine):
    return np.vstack((affine, [0, 0, 1])).astype(np.float64)


def registration(src, dst, src_land, dst_land, refine):
    """Marker geometry plus approximate manually annotated scene-landmark QA."""
    src_land = np.asarray(src_land, np.float32)
    dst_land = np.asarray(dst_land, np.float32)
    affine, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    partial, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    candidates = {"marker_homography": cv2.getPerspectiveTransform(src, dst),
                  "marker_affine": as_homography(affine),
                  "marker_similarity": as_homography(partial)}
    if refine:
        # Fit only four geometry anchors, reserve the last three for QA.
        design = np.column_stack((src_land[:4], np.ones(4)))
        coef, *_ = np.linalg.lstsq(design, dst_land[:4], rcond=None)
        candidates["scene_affine"] = as_homography(coef.T)
    qa = {}
    for name, mat in candidates.items():
        err = np.linalg.norm(transform_points(src_land, mat) - dst_land, axis=1)
        qa[name] = {"anchor_errors_tiles": err[:4], "qa_errors_tiles": err[4:],
                    "qa_mean_tiles": float(err[4:].mean()), "qa_max_tiles": float(err[4:].max()),
                    "marker_mean_tiles": float(np.linalg.norm(transform_points(src, mat)-dst, axis=1).mean())}
    selected = min(qa, key=lambda n: qa[n]["qa_mean_tiles"]) if refine else "marker_affine"
    return candidates[selected], {"selected": selected, "candidates": qa, "matrix": candidates[selected]}


def warp(cube, valid, hmat, shape):
    """Require all contributing linear interpolation samples to be valid."""
    h, w = shape
    numerator = cv2.warpPerspective(np.where(valid, cube, 0).astype(np.float32), hmat, (w,h))
    weights = cv2.warpPerspective(valid.astype(np.float32), hmat, (w,h))
    mask = weights >= .999
    out = np.divide(numerator, np.maximum(weights, 1e-8))
    return out, mask


def roi_masks(shape, regions):
    yy, xx = np.indices(shape)
    masks = {}
    for r in regions:
        x, y = r["center"]
        masks[r["name"]] = (xx-x)**2+(yy-y)**2 <= r["radius"]**2
    return masks


def polygon_mask(shape, poly):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 1)
    return cv2.erode(mask, np.ones((3,3), np.uint8)).astype(bool)


def patch_stats(cube, valid, polys):
    rows = []
    for i, poly in enumerate(polys):
        mask = polygon_mask(cube.shape[:2], poly)
        row = {"patch": f"P{i+1}", "tiles": int(mask.sum()), "channels": {}}
        for c, label in enumerate(CHANNELS):
            a = cube[...,c][mask & valid[...,c]]
            row["channels"][label] = {"median_dn": float(np.median(a)) if len(a) else None,
                                      "valid_fraction": float(len(a)/max(mask.sum(),1)),
                                      "n": int(len(a))}
        rows.append(row)
    return rows


def reference_gains(native, panel_stats, panel_masks, panel_targets):
    """Conservative dark-panel gain; green proxy uses calibration pixels only.

    Do not create green truth for clipped green sites. Proxy is only to assign
    a radiometric scale using unsaturated blue photosites of BN532 P3/P4.
    """
    gains, info = [], {}
    for i, ch in enumerate(CHANNELS):
        rows = panel_stats[ch]
        chosen = []
        for k in (2,3):
            a = rows[k]["channels"][ch]
            if a["valid_fraction"] >= .80 and a["median_dn"] is not None:
                chosen.append((k,a["median_dn"],"nominal"))
        proxy = None
        if ch == "G" and len(chosen) < 2:
            cube, valid = native[ch]
            # Calibrate from the matched unsaturated P4 sites, independent of
            # scene model folds. B sites respond to green but are not clipped.
            mask = panel_masks[ch][3] & valid[...,1] & valid[...,2] & (cube[...,2] > 100)
            ratios = cube[...,1][mask]/cube[...,2][mask]
            if len(ratios) < 30:
                raise RuntimeError("Insufficient unsaturated paired P4 tiles for green panel proxy")
            ratio = float(np.median(ratios))
            proxy = {"G_over_B_median": ratio, "n": len(ratios),
                     "ratio_p10_p90": np.percentile(ratios, [10,90]),
                     "max_paired_P4_B_dn": float(np.max(cube[...,2][mask]))}
            chosen = []
            # P3 would require large extrapolation past the clipping plateau;
            # use P4 alone as a provisional scale and report P3 separately.
            for k in (3,):
                a = rows[k]["channels"]["B"]
                if a["valid_fraction"] >= .8 and a["median_dn"] is not None:
                    chosen.append((k, a["median_dn"]*ratio,"paired P4 B-site proxy"))
        if not chosen:
            raise RuntimeError(f"No usable calibration panels for {ch}")
        x = np.array([r[1] for r in chosen]); y = np.array([panel_targets[r[0]] for r in chosen])
        gain = float(x@y/(x@x)); gains.append(gain)
        info[ch] = {"gain": gain, "panels": [{"patch": f"P{k+1}", "nominal_dn": v,
                    "method": m, "anchor": panel_targets[k], "fit": gain*v} for k,v,m in chosen],
                    "panel_rmse": float(np.sqrt(np.mean((x*gain-y)**2))), "proxy": proxy}
        if proxy is not None:
            p3 = rows[2]["channels"]["B"]["median_dn"]
            info[ch]["P3_extrapolated_check_only"] = {"med_B_dn":p3,"predicted_green_dn":p3*ratio,
                "scaled_proxy":p3*ratio*gain,"anchor":panel_targets[2]}
    return np.array(gains), info


def response_matrix(aligned, train):
    """Within-filter CFA ratios, learned on unsaturated training tiles."""
    a = np.zeros((4,4)); detail = {}
    for i, ch in enumerate(CHANNELS):
        data, valid = aligned[ch]
        diag = data[...,i]
        detail[ch] = {}
        for j, ph in enumerate(CHANNELS):
            m = train & valid[...,i] & valid[...,j] & (diag > 100)
            v = data[...,j][m]/diag[m]
            if not len(v):
                raise RuntimeError(f"No unsaturated samples for {ch}/{ph}")
            a[j,i] = np.median(v)
            detail[ch][ph] = {"median": a[j,i], "p10_p90": np.percentile(v,[10,90]), "n": len(v)}
    return a, detail


def fit_model(x, y, kind, alpha=0.0):
    """Return coefficients in original units: y = x @ A + b."""
    if kind == "gain":
        return np.diag(np.sum(x*y,axis=0)/np.maximum(np.sum(x*x,axis=0),1e-12)), np.zeros(4)
    if kind == "diagonal_affine":
        slopes, offsets = [], []
        for i in range(4):
            c, *_ = np.linalg.lstsq(np.column_stack((x[:,i],np.ones(len(x)))),y[:,i],rcond=None)
            slopes.append(c[0]); offsets.append(c[1])
        return np.diag(slopes), np.array(offsets)
    mean, std = x.mean(0), np.maximum(x.std(0),1e-9)
    ym = y.mean(0); z = (x-mean)/std
    a = np.linalg.solve(z.T@z/len(x) + alpha*np.eye(4), z.T@(y-ym)/len(x))/std[:,None] if alpha else np.linalg.lstsq(z,y-ym,rcond=None)[0]/std[:,None]
    return a, ym-mean@a


def metrics(y, pred):
    if not len(y): return {"n": 0}
    e = pred-y
    rmse = np.sqrt(np.mean(e**2,axis=0))
    corr = [float(np.corrcoef(y[:,i],pred[:,i])[0,1]) if np.std(y[:,i])>0 and np.std(pred[:,i])>0 else None for i in range(4)]
    den_y = y[:,3]+y[:,0]; den_p = pred[:,3]+pred[:,0]
    m = (den_y>.02)&(den_p>.02)&(y[:,[0,3]]>=0).all(1)&(pred[:,[0,3]]>=0).all(1)
    ndvi_e = ((pred[m,3]-pred[m,0])/den_p[m] - (y[m,3]-y[m,0])/den_y[m])
    return {"n": len(y), "rmse": rmse, "mean_channel_rmse": float(rmse.mean()),
            "mae": np.abs(e).mean(0), "bias": e.mean(0), "correlation": corr,
            "rgb_linear_rmse": float(np.sqrt(np.mean(e[:,:3]**2))),
            "ndvi_rmse": float(np.sqrt(np.mean(ndvi_e**2))) if len(ndvi_e) else None,
            "ndvi_mae": float(np.mean(np.abs(ndvi_e))) if len(ndvi_e) else None,
            "ndvi_bias": float(np.mean(ndvi_e)) if len(ndvi_e) else None,
            "ndvi_n": int(m.sum()), "out_of_range_fraction": float(np.mean((pred<0)|(pred>1)))}


def selection_score(m):
    return (m["mean_channel_rmse"]+m["rgb_linear_rmse"]+(m["ndvi_rmse"] if m["ndvi_rmse"] is not None else 1))/3


def grouped_cv(data, valid, ref, ref_valid, regions, out=None, name="DB"):
    """Post-QC exploratory nested leave-one-ROI-out CV, weighted by region.

    Calibration coefficients were obtained only from the physical panels.
    Screen regions solely by valid coverage, not prediction error. The outer
    group never contributes to either coefficient fit or hyperparameter choice.
    """
    valid=valid.all(-1)&ref_valid.all(-1)
    groups={}; counts={}
    for label, roi in regions.items():
        m=roi&valid; n=int(m.sum()); pct=n/max(roi.sum(),1)
        counts[label]={"valid":n,"fraction":pct,"included":n>=20 and pct>=.5}
        if counts[label]["included"]:
            groups[label]=(data[m].astype(float),ref[m].astype(float))
    result={"coverage":counts,"eligible_regions":list(groups),"min_valid":20,"min_fraction":.5}
    if len(groups)<4:
        result["status"]="insufficient spatial groups"; return result
    names=list(groups)
    methods=[("gain",0.),("diagonal_affine",0.), *[("full",a) for a in (0.,.0001,.001,.01,.1,1.)]]
    labels=[f"{k}_{a:g}" for k,a in methods]
    def fit(train, kind, alpha):
        # Equally sample each group, reproducibly, without replacement.
        rng=np.random.default_rng(850)
        n=min(80,min(len(groups[g][0]) for g in train))
        xx,yy=[],[]
        for g in train:
            x,y=groups[g]; idx=rng.choice(len(x),size=n,replace=False);xx.append(x[idx]); yy.append(y[idx])
        return fit_model(np.concatenate(xx),np.concatenate(yy),kind,alpha)
    outer={}; gathered={label:[] for label in labels+["nested_selected"]}
    for test in names:
        train=[g for g in names if g!=test]; inner={}
        for (kind,alpha),label in zip(methods,labels):
            scores=[]
            for val in train:
                a,b=fit([g for g in train if g!=val],kind,alpha)
                x,y=groups[val];scores.append(selection_score(metrics(y,x@a+b)))
            inner[label]=float(np.mean(scores))
        chosen=min(inner,key=inner.get); x,y=groups[test]; outer[test]={"inner_selected":chosen,"inner_scores":inner,"test_metrics":{}}
        for (kind,alpha),label in zip(methods,labels):
            a,b=fit(train,kind,alpha);pred=x@a+b; m=metrics(y,pred)
            outer[test]["test_metrics"][label]=m;gathered[label].append((y,pred,m))
            if label==chosen: gathered["nested_selected"].append((y,pred,m));outer[test]["nested_test_metrics"]=m
    summary={}
    for label,vals in gathered.items():
        agg=metrics(np.concatenate([v[0] for v in vals]),np.concatenate([v[1] for v in vals]))
        summary[label]={"pooled":agg,"region_mean_rmse":np.mean([v[2]["rmse"] for v in vals],axis=0),
            "region_mean_rgb_rmse":float(np.mean([v[2]["rgb_linear_rmse"] for v in vals])),
            "region_mean_ndvi_rmse":float(np.mean([v[2]["ndvi_rmse"] for v in vals if v[2]["ndvi_rmse"] is not None])),
            "region_mean_selection_score":float(np.mean([selection_score(v[2]) for v in vals]))}
    # Best fixed algorithm retrospectively picked from outer-fold results. This
    # is a candidate for a future independent test, not an unbiased estimate
    # of the accuracy of the model-selection process (see nested_selected).
    best=min(labels,key=lambda label:summary[label]["region_mean_selection_score"])
    kind,alpha=methods[labels.index(best)]
    a,b=fit(names,kind,alpha)
    result.update({"status":"exploratory grouped cross-validation","outer":outer,"summary":summary,
                   "best_fixed_posthoc":best,"provisional_all_regions_coefficients":{"A":a,"b":b}})
    if out is not None:
        pred=data@a+b
        tifffile.imwrite(out/f"{name}_grouped_candidate_R_G_B_IR.tiff",np.where(valid[...,None],pred,np.nan).astype(np.float32),photometric="minisblack")
        cv2.imwrite(str(out/f"{name}_grouped_candidate_rgb.png"),cv2.cvtColor(preview(pred,valid),cv2.COLOR_RGB2BGR))
        ndi=ndvi_false_color(ndvi(pred),-.2,.7);ndi[~valid]=0
        cv2.imwrite(str(out/f"{name}_grouped_candidate_ndvi.png"),cv2.cvtColor(ndi,cv2.COLOR_RGB2BGR))
        # Visual comparison of actual outer-fold held-out predictions, rather
        # than training-fit renderings. Plot the same reference units/limits.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,5,figsize=(14,5.7),layout="constrained")
        all_plot=np.concatenate([np.concatenate([np.concatenate((v[0],v[1]),axis=0) for v in gathered[label]]) for label in ("gain_0",best)])
        plot_lo=min(0.,float(all_plot.min())); plot_hi=max(.1,float(all_plot.max()))
        for row,label in enumerate(("gain_0",best)):
            y=np.concatenate([v[0] for v in gathered[label]]);p=np.concatenate([v[1] for v in gathered[label]])
            for i,ch in enumerate(CHANNELS):
                ax=axes[row,i];ax.scatter(y[:,i],p[:,i],s=4,alpha=.4);ax.plot([plot_lo,plot_hi],[plot_lo,plot_hi],"k--",lw=.7)
                ax.set(xlim=(plot_lo,plot_hi),ylim=(plot_lo,plot_hi),title=f"{ch}: {label}",xlabel="Reference",ylabel="Recovered")
            ax=axes[row,4];ax.scatter(ndvi(y),ndvi(p),s=4,alpha=.4);ax.plot([-1,1],[-1,1],"k--",lw=.7)
            ax.set(xlim=(-1,1),ylim=(-1,1),title=f"NDVI: {label}",xlabel="Reference",ylabel="Recovered")
        fig.suptitle("Held-out region predictions — provisional panel scale")
        fig.savefig(out/f"{name}_grouped_cv_scatter.png",dpi=150);plt.close(fig)
        # Provisional all-region fit previews are separate from held-out plots.
        ga,gb=fit(names,"gain",0.)
        fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
        for i,(title,cube) in enumerate((("Narrowband reference",ref),("Gains-only fit",data@ga+gb),(f"4-channel candidate ({best})",pred))):
            axes[0,i].imshow(preview(cube,valid));axes[0,i].set_title(title)
            ndi=ndvi_false_color(ndvi(cube),-.2,.7);ndi[~valid]=0
            axes[1,i].imshow(ndi);axes[1,i].set_title("NDVI (display: -0.2 to 0.7)")
            for ax in axes[:,i]:ax.axis("off")
        fig.suptitle("All-region fit illustration; black = masked, NOT zero reflectance")
        fig.savefig(out/f"{name}_grouped_candidate_comparison.png",dpi=150);plt.close(fig)
        with (out/f"{name}_grouped_metrics.csv").open("w",newline="",encoding="utf-8") as file:
            writer=csv.writer(file);writer.writerow(["model","n","region_rmse_R","region_rmse_G","region_rmse_B","region_rmse_IR","region_rgb_rmse","region_ndvi_rmse","pooled_ndvi_rmse","region_score"])
            for label,m in summary.items():
                writer.writerow([label,m["pooled"]["n"],*m["region_mean_rmse"],m["region_mean_rgb_rmse"],m["region_mean_ndvi_rmse"],m["pooled"]["ndvi_rmse"],m["region_mean_selection_score"]])
    return result


def preview(cube, valid):
    rgb = np.uint8(np.clip(np.nan_to_num(cube[...,:3]),0,1)**(1/2.2)*255)
    rgb[~valid] = 0
    return rgb


def ndvi(cube):
    den = cube[...,3]+cube[...,0]
    return np.divide(cube[...,3]-cube[...,0], den, out=np.zeros_like(den), where=den>.02)


def evaluate_control(name, data, valid, ref, ref_valid, folds, region_masks, out):
    all_valid = valid.all(-1) & ref_valid.all(-1)
    coverage = {k: int((m&all_valid).sum()) for k,m in folds.items()}
    split = {k: m&all_valid for k,m in folds.items()}
    result = {"coverage": coverage, "models": {}}
    if min(coverage.values()) < 20:
        result["status"] = "insufficient unsaturated overlap in one or more folds"
        return result, None
    # Equalize ROI contribution so the board/moss area does not dominate fitting.
    # Use deterministic equal-size subsamples per training region, no test observations.
    rng = np.random.default_rng(850)
    train_groups = [np.flatnonzero(m&split["train"]) for m in region_masks.values() if (m&split["train"]).any()]
    chosen = np.concatenate([rng.choice(g,size=min(80,len(g)),replace=False) for g in train_groups])
    x = data.reshape(-1,4)[chosen].astype(float); y = ref.reshape(-1,4)[chosen].astype(float)
    std = np.maximum(x.std(0),1e-9)
    result["train_design_singular_values_standardized"] = np.linalg.svd((x-x.mean(0))/std,compute_uv=False)
    result["train_design_condition"] = float(np.linalg.cond((x-x.mean(0))/std))
    methods = [("gain",0.),("diagonal_affine",0.), *[("full",a) for a in (0.,.0001,.001,.01,.1,1.)]]
    best = None
    best_score = np.inf
    preds = {}
    for kind, alpha in methods:
        label = f"{kind}_{alpha:g}"
        a,b = fit_model(x,y,kind,alpha)
        pred = data@a+b
        preds[label]=pred.astype(np.float32)
        scores = {k:metrics(ref[m],pred[m]) for k,m in split.items()}
        result["models"][label] = {"A": a, "b": b, "metrics": scores,
            "region_metrics": {r:metrics(ref[m&all_valid],pred[m&all_valid]) for r,m in region_masks.items()}}
        # Equal weight on four channel RMSE, RGB RMSE, NDVI RMSE; all dimensionless.
        v = scores["validation"]
        score = selection_score(v)
        result["models"][label]["validation_selection_score"] = score
        if score < best_score:
            best,best_score=label,score
    result["selected_on_validation"] = best
    result["status"] = "exploratory"
    for label in ("gain_0",best):
        pred = preds[label]
        tifffile.imwrite(out/f"{name}_{label}_R_G_B_IR.tiff", np.where(all_valid[...,None],pred,np.nan), photometric="minisblack")
        cv2.imwrite(str(out/f"{name}_{label}_rgb.png"),cv2.cvtColor(preview(pred,all_valid),cv2.COLOR_RGB2BGR))
        ndi = ndvi_false_color(ndvi(pred),-.2,.7); ndi[~all_valid]=0
        cv2.imwrite(str(out/f"{name}_{label}_ndvi.png"),cv2.cvtColor(ndi,cv2.COLOR_RGB2BGR))
    return result, preds[best]


def run(cfg, raw_dir, out, black):
    out.mkdir(parents=True,exist_ok=True)
    target=yaml.safe_load((ROOT/cfg["target"]).read_text())
    refcfg=yaml.safe_load((ROOT/cfg["target_reference"]).read_text())
    # Provisional shared panel reflectance scale, not wavelength certification.
    panel_targets=[float(np.mean([p[c] for c in ("red","green","ir")])) for p in refcfg["patches"]]
    native={}; panel_stats={}; panel_masks={}; marker={}; qc={}; source_images={}
    for name, filename in cfg["captures"].items():
        path=raw_dir/filename
        payload=path.read_bytes(); raw=np.frombuffer(payload,dtype="<u2").reshape(cfg["raw_shape"])
        cube,valid,phases=tiles(raw,cfg["clip_dn"],black)
        corners,n,spread=detect(cube,cfg["marker_id"]); marker[name]=corners
        polys=patch_polygons(corners,target)
        panel_masks[name]=[polygon_mask(cube.shape[:2],p) for p in polys]
        panel_stats[name]=patch_stats(cube,valid,polys)
        native[name]=(cube,valid)
        qc[name]={"file":filename,"sha256":hashlib.sha256(payload).hexdigest(),"max_dn":int(raw.max()),
                  "phase_medians_dn":np.median(phases,axis=(0,1)),
                  "phase_clip_fraction":np.mean(phases>=cfg["clip_dn"],axis=(0,1)),
                  "channel_valid_tile_fraction":valid.mean((0,1)),"marker_detections":n,"marker_corners":corners,"corner_spread_tiles":spread}
        im=cv2.cvtColor(stretch(cube.mean(-1)),cv2.COLOR_GRAY2BGR)
        cv2.polylines(im,[np.round(corners).astype(np.int32)],True,(0,255,0),1)
        for j,p in enumerate(polys):
            cv2.polylines(im,[np.round(p).astype(np.int32)],True,(0,255,255),1)
            cv2.putText(im,str(j+1),tuple(np.round(p.mean(0)).astype(int)),0,.35,(0,255,255),1)
        source_images[name]=im
        cv2.imwrite(str(out/f"{name}_target.png"),im)
    shape=native["DB"][0].shape[:2]
    region_masks=roi_masks(shape,cfg["regions"])
    folds={k:np.logical_or.reduce([region_masks[r["name"]] for r in cfg["regions"] if r["fold"]==k]) for k in ("train","validation","test")}
    aligned={}; registration_info={}; overlays=[]
    for name,(cube,valid) in native.items():
        if name=="DB":
            mat=np.eye(3); registration_info[name]={"selected":"identity","matrix":mat}
        else:
            mat,registration_info[name]=registration(marker[name],marker["DB"],cfg["landmarks"][name],cfg["landmarks"]["DB"],name!="NONE")
        aligned[name]=warp(cube,valid,mat,shape)
        im=cv2.warpPerspective(source_images[name],mat,(shape[1],shape[0]))
        for r in cfg["regions"]:
            color={"train":(0,220,0),"validation":(0,220,255),"test":(255,100,20)}[r["fold"]]
            cv2.circle(im,tuple(r["center"]),r["radius"],color,1)
        cv2.putText(im,name+" "+registration_info[name]["selected"],(5,14),0,.4,(255,255,255),1)
        cv2.imwrite(str(out/f"{name}_aligned_rois.png"),im);overlays.append(im)
    cv2.imwrite(str(out/"alignment_montage.png"),np.concatenate([np.concatenate(overlays[i:i+3],1) for i in (0,3)],0))
    gains,normalization=reference_gains(native,panel_stats,panel_masks,panel_targets)
    ref=np.stack([aligned[ch][0][...,i]*gains[i] for i,ch in enumerate(CHANNELS)],-1).astype(np.float32)
    ref_valid=np.stack([aligned[ch][1][...,i] for i,ch in enumerate(CHANNELS)],-1)
    tifffile.imwrite(out/"reference_R_G_B_IR.tiff",np.where(ref_valid,ref,np.nan),photometric="minisblack")
    cv2.imwrite(str(out/"reference_rgb.png"),cv2.cvtColor(preview(ref,ref_valid[...,:3].all(-1)),cv2.COLOR_RGB2BGR))
    ndi=ndvi_false_color(ndvi(ref),-.2,.7); ndi[~(ref_valid[...,0]&ref_valid[...,3])]=0
    cv2.imwrite(str(out/"reference_ndvi.png"),cv2.cvtColor(ndi,cv2.COLOR_RGB2BGR))
    # Individual narrowband reference images and mosaic (invalid = black).
    panels=[]
    for i,ch in enumerate(CHANNELS):
        g=np.uint8(np.clip(ref[...,i],0,1)**(1/2.2)*255);g[~ref_valid[...,i]]=0
        cv2.imwrite(str(out/f"reference_{ch}.png"),g);panels.append(g)
    cv2.imwrite(str(out/"reference_channels.png"),np.concatenate(panels,1))
    response, detail=response_matrix(aligned,folds["train"])
    # Empirical optical-column sensitivity diagnostics; not a DB850 forward model.
    response_info={"rows_photosites":CHANNELS,"columns_filters":CHANNELS,"matrix":response,"detail":detail,
                   "singular_values":np.linalg.svd(response,compute_uv=False),"condition":np.linalg.cond(response)}
    db,db_pred=evaluate_control("DB",*aligned["DB"],ref,ref_valid,folds,region_masks,out)
    ctrl,ctrl_pred=evaluate_control("NONE",*aligned["NONE"],ref,ref_valid,folds,region_masks,out)
    db_cv=grouped_cv(*aligned["DB"],ref,ref_valid,region_masks,out,"DB")
    no_cv=grouped_cv(*aligned["NONE"],ref,ref_valid,region_masks,out,"NONE")
    common=ref_valid.all(-1)&aligned["DB"][1].all(-1)&aligned["NONE"][1].all(-1)
    common_test=common&folds["test"]
    controls_common={"n":int(common_test.sum())}
    if db_pred is not None and ctrl_pred is not None and common_test.any():
        controls_common["DB"]=metrics(ref[common_test],db_pred[common_test]);controls_common["NONE"]=metrics(ref[common_test],ctrl_pred[common_test])
    result={"black_dn_assumption":black,"clip_dn_screening":cfg["clip_dn"],"raw_pattern":RAW_PATTERN,
            "channels":CHANNELS,"shape_tiles":shape,"raw_qc":qc,"registration":registration_info,"panels":panel_stats,
            "panel_anchors_provisional":panel_targets,"normalization":normalization,"reference_valid_fraction":ref_valid.mean((0,1)),
            "response":response_info,"regions":cfg["regions"],"fold_possible_tiles":{k:int(v.sum()) for k,v in folds.items()},
            "DB":db,"NONE":ctrl,"common_test_control":controls_common,"DB_grouped_cv":db_cv,"NONE_grouped_cv":no_cv}
    write_json(out/"tile_report.json",result)
    with (out/"model_metrics.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file);writer.writerow(["input","model","fold","n","rmse_R","rmse_G","rmse_B","rmse_IR","rgb_rmse","ndvi_rmse","ndvi_n","selection_score"])
        for name,data in [("DB",db),("NONE",ctrl)]:
            for label,model in data["models"].items():
                for fold,m in model["metrics"].items():
                    writer.writerow([name,label,fold,m["n"],*m["rmse"],m["rgb_linear_rmse"],m["ndvi_rmse"],m["ndvi_n"],model["validation_selection_score"]])
    print(f"Output: {out}")
    print(f"DB status: {db['status']}; valid tiles {db['coverage']}; selected {db.get('selected_on_validation')}")
    print(f"NONE status: {ctrl['status']}; valid tiles {ctrl['coverage']}; selected {ctrl.get('selected_on_validation')}")
    print(f"Empirical narrowband matrix condition: {response_info['condition']:.2f}")
    print(f"DB grouped CV: {db_cv['status']}, regions {db_cv['eligible_regions']}")
    print(f"NONE grouped CV: {no_cv['status']}, regions {no_cv['eligible_regions']}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path(__file__).with_name("tile_config.yaml"))
    p.add_argument("--raw-dir",type=Path,default=Path(r"C:\Users\jayal\droid-data\raw"))
    p.add_argument("--out",type=Path,default=ROOT/"outputs/experiments/narrowband_reconstruction/tile_v1")
    p.add_argument("--black-dn",type=float)
    args=p.parse_args(); cfg=yaml.safe_load(args.config.read_text())
    run(cfg,args.raw_dir,args.out,cfg["black_dn"] if args.black_dn is None else args.black_dn)


if __name__=="__main__":
    main()
