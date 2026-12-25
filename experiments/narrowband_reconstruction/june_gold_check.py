"""Frozen model comparison to same-date calibrated MAPIR reference captures.

Registration selection uses only measured IR, marker geometry and manually
outlined tray interiors (not model predictions or reference NDVI).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import tifffile
from PIL import Image

from mira220.comparison import load_rgn_tiff, block_regression_values
from mira220.correction import load_yaml
from mira220.imaging import patch_polygons
from .historical_ndvi_run import ARCHIVE, NAMES, difference_metrics, map_preview
from .june_ndvi_run import DATES, june_captures
from .tile_run import ROOT, tiles, detect, as_homography, transform_points, stretch, write_json

# Interior of the plant/grass tray, drawn on original RAW-derived contact
# sheets, before viewing any reference/model NDVI comparison. Coordinates
# are fractions of image width and height, ordered clockwise.
TRAY = {
    '2026-06-04_19_47_41': [( .16,.25),(.82,.25),(.86,.75),(.12,.75)],
    '2026-06-04_19_47_50': [( .13,.22),(.88,.23),(.91,.77),(.08,.77)],
    '2026-06-04_19_48_10': [( .14,.21),(.85,.22),(.87,.69),(.10,.70)],
    '2026-06-04_19_48_23': [( .22,.31),(.79,.32),(.83,.76),(.18,.75)],
    '2026-06-05_19_43_34': [( .16,.28),(.85,.27),(.89,.77),(.12,.80)],
    '2026-06-05_19_44_27': [( .14,.24),(.87,.28),(.89,.82),(.10,.79)],
    '2026-06-05_19_45_30': [( .12,.25),(.92,.24),(.94,.82),(.10,.82)],
    '2026-06-06_11_19_54': [( .13,.28),(.85,.28),(.87,.81),(.10,.81)],
    '2026-06-06_11_20_00': [( .14,.29),(.85,.30),(.88,.81),(.11,.81)],
    '2026-06-06_11_20_08': [( .23,.37),(.83,.38),(.86,.83),(.19,.82)],
    '2026-06-06_11_20_26': [( .02,.02),(.98,.02),(.98,.77),(.04,.77)],
}
LABELS = ['Old Macbeth CCM', 'Old flat_patch_v1', 'New native ridge']


def poly_mask(shape, points):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(points).astype(np.int32), 1)
    return mask.astype(bool)


def target_mask(shape, marker, target):
    polys = patch_polygons(marker, dict(target, inset_fraction=0))
    hull = cv2.convexHull(np.concatenate([marker, *polys]).astype(np.float32))
    mask = poly_mask(shape, hull)
    margin = max(3, round(np.linalg.norm(marker[1] - marker[0]) * .20))
    return cv2.dilate(mask.astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool)


def corr(a, b, m):
    a,b = a[m],b[m]
    return float(np.corrcoef(a,b)[0,1]) if a.size > 2 and a.std() > 0 and b.std() > 0 else -1.


def select_pair(raw_ir, raw_valid, marker, roi, golds, target):
    shape = raw_ir.shape
    h,w = shape
    raw_smooth = cv2.GaussianBlur(raw_ir, (0,0), 1.5)
    raw_detail = raw_smooth - cv2.GaussianBlur(raw_smooth, (0,0), 8)
    raw_target = target_mask(shape, marker, target)
    basis = roi & raw_valid & ~raw_target
    candidates = []
    best = None
    for path,g,gmarker in golds:
        af,_ = cv2.estimateAffine2D(gmarker, marker, method=cv2.LMEDS)
        sim,_ = cv2.estimateAffinePartial2D(gmarker, marker, method=cv2.LMEDS)
        matrices = {'homography':cv2.getPerspectiveTransform(gmarker,marker),
                    'affine':as_homography(af), 'similarity':as_homography(sim)}
        gtarget = target_mask(g.shape[:2], gmarker, target)
        for method,matrix in matrices.items():
            aligned = cv2.warpPerspective(g, matrix, (w,h))
            overlap = cv2.warpPerspective(np.ones(g.shape[:2],np.float32), matrix, (w,h)) >= .999
            exclude = cv2.warpPerspective(gtarget.astype(np.uint8), matrix, (w,h), flags=cv2.INTER_NEAREST).astype(bool)
            support = overlap & ~exclude & ~raw_target
            mask = cv2.erode((support & basis).astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
            cov = float(mask.sum()/max(1,basis.sum()))
            gs = cv2.GaussianBlur(aligned[...,2],(0,0),1.5)
            gd = gs - cv2.GaussianBlur(gs,(0,0),8)
            broad = corr(raw_smooth,gs,mask)
            detail = corr(raw_detail,gd,mask)
            err = float(np.linalg.norm(transform_points(gmarker,matrix)-marker,axis=1).mean())
            score = (.65*broad + .35*detail)*np.sqrt(cov)
            info = {'reference':str(path),'transform':method,'matrix':matrix,'roi_overlap':cov,
                    'ir_correlation':broad,'ir_detail_correlation':detail,'marker_error_tiles':err,'score':score}
            candidates.append(info)
            if cov >= .50 and broad >= .40 and err <= 2.0 and (best is None or score > best[0]['score']):
                best = info,aligned,support
    return best,candidates


def aggregate(a):
    h,w = a.shape
    return a.reshape(h//4,4,w//4,4).mean((1,3))


def gold_ndvi(rgn):
    red,nir = rgn[...,0],rgn[...,2]
    return np.divide(nir-red,nir+red,out=np.full_like(red,np.nan),where=(nir+red)>.02)


def metrics_on_region(gold, predictions, mask, block=8):
    results = {}
    for k,a in predictions.items():
        gv,pv = block_regression_values(gold,a,mask,block_size=block)
        results[k] = dict(difference_metrics(gv,pv,np.ones(gv.shape,bool)),
            reference_mean=float(gv.mean()) if gv.size else None,
            model_mean=float(pv.mean()) if pv.size else None)
    return results


def run(archive, out):
    target = load_yaml(ROOT/'config/targets/aruco830_flat_patches.yaml')
    golds = {}
    for date in DATES:
        paths = sorted((archive/date/'Survey3N_RGN/tiff16/Reflectance_Calibrated_Images').glob('*.tif'))
        golds[date] = []
        for path in paths:
            g = load_rgn_tiff(path)
            h,w = g.shape[:2]
            g = cv2.resize(g,(round(w*1000/h),1000), interpolation=cv2.INTER_AREA)
            gm,_,_ = detect(g,830)
            golds[date].append((path,g,gm))
    rows = []; unmatched = []; pending = []; montage = []; qa_montage = []
    for label,path in june_captures(archive):
        if label not in TRAY:
            unmatched.append({'capture':label,'reason':'Different scene: no same-date calibrated MAPIR reference'})
            continue
        dest = out/label
        if not (dest/'common_mask.tiff').exists():
            pending.append(label); continue
        raw = np.fromfile(path,dtype='<u2').reshape(1400,1600)
        cube,valid,_ = tiles(raw,3500,0)
        raw_ir = cube[...,3]
        marker,_,_ = detect(cube,830)
        roi = poly_mask(raw_ir.shape, np.array(TRAY[label])*np.array(raw_ir.shape[::-1]))
        best,candidates = select_pair(raw_ir,valid.all(-1),marker,roi,golds[label[:10].replace('-','')],target)
        if best is None:
            unmatched.append({'capture':label,'reason':'Registration acceptance criteria not met','candidates':candidates}); continue
        info,aligned,support = best
        gold = gold_ndvi(aligned)
        models = {k:aggregate(tifffile.imread(dest/f'{k}_NDVI.tiff')) for k in NAMES}
        common = aggregate(tifffile.imread(dest/'common_mask.tiff')) >= 1.
        common &= support & np.isfinite(gold) & np.logical_and.reduce([np.isfinite(a) for a in models.values()])
        mask = common & roi
        metrics = metrics_on_region(gold,models,mask)
        if metrics[NAMES[0]]['n'] < 100:
            unmatched.append({'capture':label,'reason':'Fewer than 100 common 32x32 RAW blocks','registration':info}); continue
        row = {'capture':label,'registration':info,'candidates':candidates,'tray_coverage':float(mask.sum()/roi.sum()),
               'full_frame_coverage':float(common.mean()),'tray_32px':metrics,
               'tray_16px':metrics_on_region(gold,models,mask,4),
               'full_frame_32px':metrics_on_region(gold,models,common)}
        rows.append(row)
        tifffile.imwrite(dest/'MAPIR_aligned_NDVI.tiff',np.where(support,gold,np.nan),photometric='minisblack')
        tifffile.imwrite(dest/'MAPIR_common_tray_mask.tiff',mask.astype(np.uint8),photometric='minisblack')
        view = np.array(Image.open(dest/'scene_RGB_preview.png'))
        view = cv2.resize(view,raw_ir.shape[::-1],interpolation=cv2.INTER_AREA)
        cv2.polylines(view,[np.round(np.array(TRAY[label])*np.array(raw_ir.shape[::-1])).astype(np.int32)],True,(255,255,255),1)
        ims = [view,map_preview(gold,mask),*[map_preview(models[k],mask) for k in NAMES]]
        titles = ['Scene / tray ROI',f'MAPIR (mean {metrics[NAMES[0]]["reference_mean"]:.3f})',
                   *[f'{name}\nRMSE {metrics[k]["rmse"]:.3f} | r {metrics[k]["pearson"]:.3f}' for name,k in zip(LABELS,NAMES)]]
        fig,axes = plt.subplots(1,5,figsize=(13,3.2),layout='constrained')
        for ax,im,title in zip(axes,ims,titles): ax.imshow(im); ax.set_title(title,fontsize=9); ax.axis('off')
        fig.suptitle(f'{label} | MAPIR {Path(info["reference"]).stem} | common tray support; gray excluded')
        fig.savefig(dest/'MAPIR_comparison.png',dpi=125); plt.close(fig)
        montage.append((label,ims,titles))
        a,b = stretch(raw_ir),stretch(aligned[...,2]); b[~support]=0
        overlay = np.stack([a,b,b],axis=-1)
        qa_montage.append((label,[a,b,overlay],info))
        print(label,Path(info['reference']).name,info['transform'], 'IR r',round(info['ir_correlation'],3),'detail',round(info['ir_detail_correlation'],3),'blocks',metrics[NAMES[0]]['n'], 'RMSE', [round(metrics[k]['rmse'],3) for k in NAMES],flush=True)
    if montage:
        fig,axes = plt.subplots(len(montage),5,figsize=(13,2.6*len(montage)),layout='constrained',squeeze=False)
        for axrow,(label,ims,titles) in zip(axes,montage):
            for ax,im,title in zip(axrow,ims,titles): ax.imshow(im); ax.set_title(title,fontsize=8); ax.set_xticks([]); ax.set_yticks([])
            axrow[0].set_ylabel(label,fontsize=8)
        fig.suptitle('June 2026 | same-date calibrated MAPIR vs frozen Mira models | shared tray support | NDVI -0.2 to +0.7')
        fig.savefig(out/'june_MAPIR_comparison.png',dpi=120); plt.close(fig)
        fig,axes = plt.subplots(len(qa_montage),3,figsize=(9,2.5*len(qa_montage)),layout='constrained',squeeze=False)
        for axrow,(label,ims,info) in zip(axes,qa_montage):
            for ax,im,title in zip(axrow,ims,['Mira raw IR','Registered MAPIR IR','Overlay (red/cyan)']):
                ax.imshow(im,cmap='gray' if im.ndim==2 else None); ax.set_title(title,fontsize=8); ax.set_xticks([]); ax.set_yticks([])
            axrow[0].set_ylabel(label,fontsize=8)
        fig.suptitle('Registration QA | raw IR (not predicted NDVI)')
        fig.savefig(out/'june_registration_QA.png',dpi=115); plt.close(fig)
    write_json(out/'june_MAPIR_report.json',{'results':rows,'unmatched':unmatched,'pending':pending,
          'limitations':'Same-date shared tray; approximate ArUco registration selected using original IR correlation; no NDVI-driven matching. Common valid 32x32 RAW blocks with >=95% valid tiles; 16x16 sensitivity. Repeated views are not independent scenes. June 4 includes original flat_patch_v1 calibration data. MAPIR is a calibrated comparison reference, not metrological truth. Three unmatched scenes have no corresponding reference.'})
    with (out/'june_MAPIR_metrics.csv').open('w',newline='') as f:
        dw = csv.writer(f); dw.writerow(['capture','reference','transform','ir_r','ir_detail_r','tray_coverage','model','blocks','reference_mean','model_mean','bias','rmse','mae','pearson'])
        for row in rows:
            info = row['registration']
            for k,m in row['tray_32px'].items():
                dw.writerow([row['capture'],Path(info['reference']).name,info['transform'],info['ir_correlation'],info['ir_detail_correlation'],row['tray_coverage'],k,m['n'],m['reference_mean'],m['model_mean'],m['mean_bias'],m['rmse'],m['mae'],m['pearson']])
    print('Matched',len(rows),'unmatched',len(unmatched),'pending',pending,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ARCHIVE)
    p.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/narrowband_reconstruction/june_ndvi_v1')
    args=p.parse_args(); run(args.archive,args.out)
