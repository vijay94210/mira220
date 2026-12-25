"""Phase 2: proxy narrowband references and constrained spectral correction.

Run: python -m experiments.narrowband_reconstruction.physics_run
No changes to the production Mira220 pipeline. All estimates retain provenance.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import tifffile
import yaml
from scipy.optimize import lsq_linear, least_squares

from mira220.imaging import patch_polygons, ndvi_false_color
from .tile_run import (ROOT, CHANNELS, RAW_PATTERN, tiles, detect, registration,
                       warp, roi_masks, polygon_mask, patch_stats, reference_gains,
                       fit_model, metrics, selection_score, preview, ndvi, write_json)


def spatial_calibration_masks(shape, excluded, block=32):
    """Fixed spatial block split; omit model ROIs, target and block boundaries."""
    yy, xx = np.indices(shape)
    key = ((xx//block)*17 + (yy//block)*29 + (xx//block)*(yy//block)*7) % 10
    safe = (~excluded) & (xx%block>=2) & (xx%block<block-2) & (yy%block>=2) & (yy%block<block-2)
    return {"train": safe&(key<6), "validation": safe&(key>=6)&(key<8), "test": safe&(key>=8)}


def robust_affine(x, y):
    """Positive affine mapping with robust residual weights and signal balancing."""
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<50 or np.ptp(x)<10:
        raise ValueError("Insufficient calibration signal range")
    scale=max(np.percentile(x,99),1.)
    design=np.column_stack((x/scale,np.ones(len(x))))
    bins=np.clip(np.floor(12*(x-x.min())/max(np.ptp(x),1.)).astype(int),0,11)
    density=np.bincount(bins,minlength=12)
    base=1/np.sqrt(density[bins]);weights=base.copy()
    coef=np.zeros(2)
    for _ in range(8):
        w=np.sqrt(weights)
        coef=lsq_linear(design*w[:,None],y*w,bounds=([0,-np.inf],[np.inf,np.inf])).x
        residual=y-design@coef
        sigma=max(5.,1.4826*np.median(np.abs(residual-np.median(residual))))
        weights=base*np.minimum(1.,2.5*sigma/np.maximum(np.abs(residual),1.))
    return float(coef[0]/scale),float(coef[1])


def dn_error(y, pred, mask):
    y=y[mask];pred=pred[mask]
    if not len(y): return {"n":0,"rmse_dn":None,"mae_dn":None,"bias_dn":None}
    e=pred-y
    return {"n":len(e),"rmse_dn":float(np.sqrt(np.mean(e**2))),"mae_dn":float(np.abs(e).mean()),"bias_dn":float(e.mean())}


def calibrate_proxy(cube, valid, phases, nominal, splits, clip, black):
    """Estimate alternative CFA class response from separate spatial blocks.

    For fitting, reject highly textured tiles within each CFA type. Validation
    and test include edges, deliberately exposing spatial/spectral residuals.
    """
    smooth=[]
    for i,ch in enumerate(CHANNELS):
        v=phases[...,RAW_PATTERN==ch].astype(float)-black
        smooth.append(np.ptp(v,axis=-1)<=np.maximum(45.,.12*np.maximum(cube[...,i],0)))
    smooth=np.stack(smooth,-1)
    dst=cube[...,nominal]
    models={}; high=dst>=.80*(clip-black)
    for j,ch in enumerate(CHANNELS):
        if j==nominal: continue
        src=cube[...,j]
        pair=valid[...,nominal]&valid[...,j]
        m=splits["train"]&pair&smooth[...,nominal]&smooth[...,j]
        a,b=robust_affine(src[m],dst[m]);pred=a*src+b
        lo,hi=np.percentile(src[m],[.1,99.9])
        # Supported only within observed predictor domain; extrapolation is
        # separately labeled, limited to 50% beyond calibrated range.
        support=(src>=lo)&(src<=hi)
        va=splits["validation"]&pair&support
        te=splits["test"]&pair&support
        vah=dn_error(dst,pred,va&high)
        va_all=dn_error(dst,pred,va)
        err=vah["rmse_dn"] if vah["n"]>=30 else va_all["rmse_dn"]
        if err is None: continue
        models[j]={"source":ch,"slope":a,"offset_dn":b,"n_train":int(m.sum()),
                   "predictor_support_dn":[float(lo),float(hi)],
                   "weight_error_dn":max(15.,err),"validation":va_all,"validation_high":vah,
                   "test":dn_error(dst,pred,te),"test_high":dn_error(dst,pred,te&high),
                   "ratio_alt_over_nominal_high":float(np.median(src[m&(dst>=np.percentile(dst[m],60))]/dst[m&(dst>=np.percentile(dst[m],60))]))}
        # High-code recovery requires high-code evidence. Fit a separate bright
        # mapping and select it on validation blocks, never the test blocks.
        bright=m&(dst>=.70*(clip-black))
        bright_validation=splits["validation"]&pair&high
        bright_test=splits["test"]&pair&high
        if bright.sum()<100 or bright_validation.sum()<50:
            models[j]["bright_model"]={"status":"insufficient bright calibration/validation evidence",
                                         "n_train":int(bright.sum()),"n_validation":int(bright_validation.sum())}
            continue
        blo,bhi=np.percentile(src[bright],[.1,99.9]);bs=(src>=blo)&(src<=bhi)
        bv=bright_validation&bs;bt=bright_test&bs
        if bv.sum()<50 or bv.sum()<.5*bright_validation.sum():
            models[j]["bright_model"]={"status":"insufficient predictor support at high signal","n_train":int(bright.sum()),"n_validation":int(bv.sum())}
            continue
        ha,hb=robust_affine(src[bright],dst[bright]);gain=float(np.median(dst[bright]/src[bright]))
        adjusted=b+float(np.median(dst[bright]-(a*src[bright]+b)))
        candidates={"bright_affine":(ha,hb),"bright_gain":(gain,0.),"bright_offset_adjusted":(a,adjusted),"global_affine":(a,b)}
        choices={k:dn_error(dst,aa*src+bb,bv) for k,(aa,bb) in candidates.items()}
        best=min(choices,key=lambda k:choices[k]["rmse_dn"]);aa,bb=candidates[best]
        models[j]["bright_model"]={"status":"calibrated","selected":best,"slope":aa,"offset_dn":bb,"n_train":int(bright.sum()),
                                   "predictor_support_dn":[float(blo),float(bhi)],"weight_error_dn":max(15.,choices[best]["rmse_dn"]),
                                   "validation":choices[best],"test_high":dn_error(dst,aa*src+bb,bt),"validation_candidates":choices}
    return models


def predict_proxy(cube, valid, models, nominal, *, censor_check):
    """Predict one nominal band using other unsaturated photosites only.

    Codes: 0 no estimate, 2 within predictor support, 3 extrapolated predictor,
    4 lower-bound-limited (only for censoring, not an observed reference).
    A clipped original is a lower-bound sanity check, never the regression target
    in this operation. A class prediction can be within predictor support but
    exceed the nominal sensor clipping limit; it is still a proxy, not truth.
    """
    est=[];supported=[];extended=[];errs=[]
    for j,z in models.items():
        src=cube[...,j];p=z["slope"]*src+z["offset_dn"]
        lo,hi=z["predictor_support_dn"];upper=hi+.5*(hi-lo)
        use=valid[...,j]&(p>0)&(src>=lo)
        est.append(p);supported.append(use&(src<=hi));extended.append(use&(src<=upper));errs.append(z["weight_error_dn"])
    if not est:
        shape=cube.shape[:2]
        return np.zeros(shape),np.zeros(shape,np.uint8),np.full(shape,np.nan),np.zeros(shape,int)
    e=np.stack(est,-1);s=np.stack(supported,-1);ex=np.stack(extended,-1);err=np.array(errs)
    support=s.any(-1);available=np.where(support[...,None],s,ex)
    w=available/(err[None,None,:]**2)
    pred=np.sum(w*e,axis=-1)/np.maximum(w.sum(-1),1e-12)
    count=available.sum(-1)
    disagreement=np.sqrt(np.sum(w*(e-pred[...,None])**2,axis=-1)/np.maximum(w.sum(-1),1e-12))
    # Conservative scale from proxy validation and between-class disagreement;
    # not a statistical confidence interval (errors may be correlated).
    base_error=np.sqrt(np.sum(w*err**2,axis=-1)/np.maximum(w.sum(-1),1e-12))
    error_scale=np.sqrt(base_error**2+disagreement**2)
    acceptable=(count>0)&(disagreement<=np.maximum(150.,1.5*base_error))
    if censor_check:
        # If nominal pixels were censored near the high-code plateau, their
        # observed tile mean is an approximate lower bound, with tolerance.
        acceptable &= pred>=cube[...,nominal]-2*error_scale
    codes=np.where(acceptable,np.where(support,2,3),0).astype(np.uint8)
    if censor_check:
        # A value below the censored mean is physically inconsistent. If the
        # estimate is close enough that its error scale overlaps the bound,
        # retain the measured lower bound with separate code 4. Never silently
        # represent it as a reconstructed point reference.
        limited=(codes>0)&(pred<cube[...,nominal])
        codes[limited]=4
        pred=np.where(limited,cube[...,nominal],pred)
    return pred,codes,error_scale,count


def augment(cube,valid,phases,nominal,splits,clip,black):
    models=calibrate_proxy(cube,valid,phases,nominal,splits,clip,black)
    if not models:
        raise RuntimeError("No calibrated alternative CFA classes")
    original=cube[...,nominal]
    pred,code,err,count=predict_proxy(cube,valid,models,nominal,censor_check=False)
    # Simulate masking nominal pixels in held-out calibration blocks. No use of
    # their measured nominal intensity for proxy selection or acceptance.
    te=splits["test"]&valid[...,nominal]&(code==2)
    test={"global_supported":dn_error(original,pred,te),"global_supported_high":dn_error(original,pred,te&(original>=.8*(clip-black)))}
    bright_models={j:m["bright_model"] for j,m in models.items() if m.get("bright_model",{}).get("status")=="calibrated"}
    pred,code,err,count=predict_proxy(cube,valid,bright_models,nominal,censor_check=False)
    th=splits["test"]&valid[...,nominal]&(code==2)&(original>=.8*(clip-black))
    test["bright_supported_high"]=dn_error(original,pred,th)
    pred,code,err,count=predict_proxy(cube,valid,bright_models,nominal,censor_check=True)
    # Only recover high-code nominal censoring, not low/no-signal invalid sites.
    native=phases[...,RAW_PATTERN==CHANNELS[nominal]]
    high_censored=np.any(native>=clip,axis=-1)&np.all(native>black,axis=-1)
    code=np.where(valid[...,nominal],1,np.where(high_censored,code,0)).astype(np.uint8)
    value=np.where(code==1,original,pred).astype(np.float32)
    err=np.where(code==1,0,err).astype(np.float32)
    test["censor_limited_count"]=int(np.sum(code==4))
    return value,code,err,models,test


def align_estimate(value,code,error,mat,shape):
    """Warp estimates conservatively and propagate worst provenance class."""
    cube=np.repeat(value[...,None],4,axis=-1)
    masks=[code==1,(code>0)&(code<=2),(code>0)&(code<=3),code>0]
    result=np.zeros(shape,np.float32);provenance=np.zeros(shape,np.uint8)
    # Higher confidence takes priority, and all contributing source sites must
    # support that confidence level.
    for label in (4,3,2,1):
        v,m=warp(cube,np.repeat(masks[label-1][...,None],4,axis=-1),mat,shape)
        okay=m[...,0];result[okay]=v[...,0][okay];provenance[okay]=label
    # Bilinear average of proxy error scales for visualization; not a formal
    # propagated uncertainty bound and excludes registration/calibration errors.
    e,_=warp(np.repeat(error[...,None],4,axis=-1),np.repeat((code>0)[...,None],4,axis=-1),mat,shape)
    return result,provenance,np.where(provenance>0,e[...,0],np.nan)


def fit_ir_subtraction(x,y,alpha=.001):
    """Constrained direct model: positive own gain, non-positive leakage terms.

    Visible channels subtract IR. Recovered IR subtracts R/G/B. Intercepts are
    free; ridge discourages extreme coefficients. x is normalized raw DN.
    """
    A=np.zeros((4,4));b=np.zeros(4)
    for j in range(4):
        nuisance=[3] if j<3 else [0,1,2]
        cols=[j]+nuisance
        design=np.column_stack((x[:,j],-x[:,nuisance],np.ones(len(x))))
        p=len(cols); n=len(x)
        ridge=np.zeros((p,p+1));ridge[:,:p]=np.eye(p)*np.sqrt(alpha*n)
        c=lsq_linear(np.vstack((design,ridge)),np.concatenate((y[:,j],np.zeros(p))),
                     bounds=(np.r_[np.zeros(p),-np.inf],np.full(p+1,np.inf))).x
        A[j,j]=c[0];A[nuisance,j]=-c[1:p];b[j]=c[-1]
    ratios={CHANNELS[j]: {"own_gain":A[j,j],"subtraction_ratios":{CHANNELS[k]:-A[k,j]/max(A[j,j],1e-12) for k in ([3] if j<3 else [0,1,2])}} for j in range(4)}
    return A,b,{"coefficients":ratios}


def fit_forward(x,y,L,alpha=.01):
    """Nonnegative optical mixing model x = y @ M.T + offset, M=L*scale.

    L is measured from the narrowband calibration blocks. DB850 has broader
    bands, so this is a constrained approximation, not an optical identity.
    Invert with ridge around the training mean to limit noise amplification.
    """
    design=np.empty((len(x)*4,8))
    design[:,:4]=(y[:,None,:]*L[None,:,:]).reshape(-1,4)
    design[:,4:]=np.tile(np.eye(4),(len(x),1))
    solution=lsq_linear(design,x.reshape(-1),bounds=(np.r_[np.full(4,1e-5),np.full(4,-np.inf)],np.full(8,np.inf))).x
    scales=solution[:4];offset=solution[4:];M=L*scales[None,:]
    sv=np.linalg.svd(M,compute_uv=False);reg=alpha*max(sv[0]**2,1e-12)
    A=M@np.linalg.inv(M.T@M+reg*np.eye(4))
    mean=y.mean(0);b=mean-(mean@M.T+offset)@A
    return A,b,{"forward_matrix":M,"channel_scales":scales,"offset":offset,"condition":np.linalg.cond(M),
                "inverse_regularization":reg,"forward_rmse":np.sqrt(np.mean((x-y@M.T-offset)**2,axis=0))}


def fit_method(name,x,y,L):
    if name=="gains":
        A,b=fit_model(x,y,"gain");return A,b,{}
    if name=="ridge_4x4":
        A,b=fit_model(x,y,"full",.01);return A,b,{}
    if name=="IR_subtract":return fit_ir_subtraction(x,y,.001)
    if name=="IR_subtract_ridge":return fit_ir_subtraction(x,y,.01)
    if name=="response_inverse":return fit_forward(x,y,L,.01)
    if name=="response_inverse_strong":return fit_forward(x,y,L,.1)
    raise ValueError(name)


METHODS=("gains","ridge_4x4","IR_subtract","IR_subtract_ridge","response_inverse","response_inverse_strong")


def equal_train(groups,excluded=None):
    names=[g for g in groups if g!=excluded]
    if len(names)<3: raise ValueError("Not enough region groups")
    ns=min(80,min(len(groups[g][0]) for g in names));rng=np.random.default_rng(850)
    xs=[];ys=[]
    for g in names:
        x,y=groups[g];idx=rng.choice(len(x),ns,replace=False);xs.append(x[idx]);ys.append(y[idx])
    return np.concatenate(xs),np.concatenate(ys)


def summarize_predictions(items):
    if not items:return None
    mm=[metrics(y,p) for y,p in items]
    return {"pooled":metrics(np.concatenate([y for y,p in items]),np.concatenate([p for y,p in items])),
            "regions":len(mm),"region_mean_rmse":np.mean([m["rmse"] for m in mm],axis=0),
            "region_mean_rgb_rmse":np.mean([m["rgb_linear_rmse"] for m in mm]),
            "region_mean_ndvi_rmse":np.mean([m["ndvi_rmse"] for m in mm if m["ndvi_rmse"] is not None]),
            "region_mean_score":np.mean([selection_score(m) for m in mm])}


def experiment_cv(x,db_valid,ref,code,regions,L):
    """Same measured-only outer test ROIs across all training reference modes.

    Model settings are fixed exploratory comparisons, not independent model
    selection. Any proxy-containing test score is reported separately.
    """
    masks={"direct":(code==1).all(-1)&db_valid,
           "supported":((code>0)&(code<=2)).all(-1)&db_valid,
           "extended":((code>0)&(code<=3)).all(-1)&db_valid,
           # Deliberate sensitivity analysis only: lower bounds used as point
           # anchors can bias a fit; do not treat as measured reference truth.
           "censor_limited_sensitivity":(code>0).all(-1)&db_valid}
    groups={};coverage={}
    for mode,valid in masks.items():
        groups[mode]={};coverage[mode]={}
        for name,roi in regions.items():
            m=valid&roi;n=int(m.sum());pct=n/max(roi.sum(),1)
            coverage[mode][name]={"valid":n,"fraction":pct,"eligible":n>=20 and pct>=.5}
            if coverage[mode][name]["eligible"]:groups[mode][name]=(x[m],ref[m])
    outcomes={};final_models={}
    tests=list(groups["direct"])
    for mode,group in groups.items():
        outcomes[mode]={};final_models[mode]={}
        if len(group)<4: continue
        for method in METHODS:
            direct_test=[];proxy_test=[];outer={}
            for name in tests:
                trainx,trainy=equal_train(group,name)
                A,b,info=fit_method(method,trainx,trainy,L)
                xt,yt=groups["direct"][name];p=xt@A+b
                direct_test.append((yt,p));outer[name]={"measured":metrics(yt,p),"fit":info}
                proxy=regions[name]&masks[mode]&~masks["direct"]
                if proxy.sum()>=10:
                    yy=ref[proxy];pp=x[proxy]@A+b;proxy_test.append((yy,pp));outer[name]["proxy_only"]=metrics(yy,pp)
            outcomes[mode][method]={"direct_test":summarize_predictions(direct_test),"proxy_test":summarize_predictions(proxy_test),"outer":outer}
            tx,ty=equal_train(group);A,b,info=fit_method(method,tx,ty,L)
            final_models[mode][method]={"A":A,"b":b,"info":info}
    return {"coverage":coverage,"direct_test_regions":tests,"outcomes":outcomes,"candidate_models_all_regions":final_models},masks


def fit_partial_channel(x,y,code,weight,j,kind,alpha):
    """Use point measurements and one-sided censored lower bounds.

    code 4 contributes max(0, lower_bound - prediction), never symmetric
    error against the bound. All other codes here are measured or proxy points.
    """
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.sqrt(weight)
    if kind=="IR_subtract":
        nuisance=[3] if j<3 else [0,1,2];cols=[j]+nuisance
        sg=np.r_[1.,-np.ones(len(nuisance))];std=np.ones(len(cols));mu=np.zeros(len(cols))
        z=x[:,cols]*sg
        lower=np.r_[np.zeros(len(cols)),-np.inf]
    else:
        cols=list(range(4));sg=np.ones(4)
        mu=np.average(x,axis=0,weights=weight);std=np.sqrt(np.average((x-mu)**2,axis=0,weights=weight));std=np.maximum(std,1e-8)
        z=(x-mu)/std;lower=np.full(5,-np.inf)
    D=np.column_stack((z,np.ones(len(z))))
    point=code!=4
    if point.sum()<20:raise RuntimeError("Insufficient point data for partial channel fit")
    ridge=np.sqrt(alpha*weight.sum());penalty=np.zeros((len(cols),len(cols)+1));penalty[:,:-1]=np.eye(len(cols))*ridge
    upper=np.full(len(cols)+1,np.inf)
    initial=lsq_linear(np.vstack((D[point]*w[point,None],penalty)),np.r_[y[point]*w[point],np.zeros(len(cols))],bounds=(lower,upper)).x
    def residual(c):
        e=D@c-y
        e=np.where(point,e,np.minimum(e,0.))
        return np.r_[w*e,penalty@c]
    result=least_squares(residual,initial,bounds=(lower,upper),max_nfev=300)
    if not result.success: raise RuntimeError(result.message)
    a=np.zeros(4);a[cols]=result.x[:-1]*sg/std
    b=float(result.x[-1]-mu@(result.x[:-1]/std))
    violations=(x@a+b<y)&(code==4)
    return a,b,{"measurements":int(np.sum(code==1)),"proxy_points":int(np.sum(code==2)),"lower_bounds":int(np.sum(code==4)),
                "lower_bound_violations":int(violations.sum())}


def partial_cv(x,db_valid,ref,code,regions,direct_tests):
    """Learn from incomplete four-channel labels, without fabricating targets.

    Hold out the same measured-only ROIs; compare partial direct measurements
    alone, adding in-support proxy points, and adding censored inequalities.
    """
    modes={"partial_measured":(1,),"partial_supported":(1,2),"partial_censored":(1,2,4)}
    direct=db_valid&(code==1).all(-1)
    outcomes={};final_models={}
    def fit(excluded,allowed,method):
        A=np.zeros((4,4));b=np.zeros(4);diagnostics={}
        for j,ch in enumerate(CHANNELS):
            xx=[];yy=[];cc=[];ww=[]
            for name,r in regions.items():
                if name==excluded:continue
                m=r&db_valid&np.isin(code[...,j],allowed);n=int(m.sum())
                if n<10:continue
                classes=code[...,j][m];weight=np.where(classes==1,1.,.5)/n
                xx.append(x[m]);yy.append(ref[...,j][m]);cc.append(classes);ww.append(weight)
            aa,bb,info=fit_partial_channel(np.concatenate(xx),np.concatenate(yy),np.concatenate(cc),np.concatenate(ww),j,method,.001 if method=="IR_subtract" else .01)
            A[:,j]=aa;b[j]=bb;diagnostics[ch]=info
        return A,b,diagnostics
    for mode,allowed in modes.items():
        outcomes[mode]={};final_models[mode]={}
        for method in ("IR_subtract","ridge_4x4"):
            collected=[];outer={}
            for name in direct_tests:
                A,b,info=fit(name,allowed,method);m=direct&regions[name];p=x[m]@A+b;y=ref[m]
                collected.append((y,p));outer[name]={"metrics":metrics(y,p),"fit":info}
            outcomes[mode][method]={"direct_test":summarize_predictions(collected),"outer":outer}
            A,b,info=fit(None,allowed,method);final_models[mode][method]={"A":A,"b":b,"info":info}
    return {"outcomes":outcomes,"candidate_models_all_regions":final_models,
            "proxy_and_bound_relative_weight":.5,"lower_bound_loss":"one-sided squared hinge"}


def run(cfg,raw_dir,out,black):
    out.mkdir(parents=True,exist_ok=True)
    target=yaml.safe_load((ROOT/cfg["target"]).read_text())
    refcfg=yaml.safe_load((ROOT/cfg["target_reference"]).read_text())
    anchors=[float(np.mean([p[c] for c in ("red","green","ir")])) for p in refcfg["patches"]]
    native={};phases={};marker={};panel_stats={};panel_masks={}
    for ch in (*CHANNELS,"DB"):
        raw=np.fromfile(raw_dir/cfg["captures"][ch],dtype="<u2").reshape(cfg["raw_shape"])
        c,v,p=tiles(raw,cfg["clip_dn"],black);native[ch]=(c,v);phases[ch]=p
        corner,_,_=detect(c,cfg["marker_id"]);marker[ch]=corner
        polys=patch_polygons(corner,target);panel_masks[ch]=[polygon_mask(c.shape[:2],p) for p in polys];panel_stats[ch]=patch_stats(c,v,polys)
    shape=native["DB"][0].shape[:2];regions=roi_masks(shape,cfg["regions"])
    exclude_master=np.logical_or.reduce(list(regions.values())).astype(np.uint8)
    exclude_master=cv2.dilate(exclude_master,np.ones((13,13),np.uint8))
    gains,normalization=reference_gains(native,panel_stats,panel_masks,anchors)
    L=np.eye(4);ref=[];codes=[];errors=[];details={};reg={}
    for i,ch in enumerate(CHANNELS):
        c,v=native[ch]
        mat,reg[ch]=registration(marker[ch],marker["DB"],cfg["landmarks"][ch],cfg["landmarks"]["DB"],True)
        excluded=cv2.warpPerspective(exclude_master,np.linalg.inv(mat),(shape[1],shape[0]),flags=cv2.INTER_NEAREST)>0
        excluded|=np.logical_or.reduce(panel_masks[ch]);excluded|=polygon_mask(shape,marker[ch]);excluded=cv2.dilate(excluded.astype(np.uint8),np.ones((5,5),np.uint8))>0
        splits=spatial_calibration_masks(shape,excluded)
        values,code,err,models,test=augment(c,v,phases[ch],i,splits,cfg["clip_dn"],black)
        for j,m in models.items():L[j,i]=m["ratio_alt_over_nominal_high"]
        a,p,e=align_estimate(values,code,err,mat,shape)
        ref.append(a*gains[i]);codes.append(p);errors.append(e*gains[i]);
        details[ch]={"models":models,"heldout_proxy_test":test,"native_code_counts":[int(np.sum(code==k)) for k in range(5)],
                     "aligned_code_counts":[int(np.sum(p==k)) for k in range(5)]}
    ref=np.stack(ref,-1);codes=np.stack(codes,-1);errors=np.stack(errors,-1)
    db,valid=native["DB"];db_valid=valid.all(-1);x=db.astype(np.float64)/3500.
    evaluation,masks=experiment_cv(x,db_valid,ref,codes,regions,L)
    partial=partial_cv(x,db_valid,ref,codes,regions,evaluation["direct_test_regions"])
    report={"channels":CHANNELS,"black_dn":black,"clip_dn":cfg["clip_dn"],"input_scale_dn":3500.,"normalization":normalization,
            "reference_provenance_labels":{"0":"invalid","1":"direct","2":"supported alternative CFA proxy","3":"extrapolated alternative CFA proxy","4":"censor-limited lower bound, not a point reference"},
            "reference_details":details,"registration":reg,"narrowband_response_matrix":L,"response_condition":np.linalg.cond(L),
            "whole_grid_common_coverage":{k:float(v.mean()) for k,v in masks.items()},"evaluation":evaluation,"partial_label_evaluation":partial}
    write_json(out/"physics_report.json",report)
    tifffile.imwrite(out/"augmented_reference_R_G_B_IR.tiff",np.where(codes>0,ref,np.nan).astype(np.float32),photometric="minisblack")
    tifffile.imwrite(out/"reference_provenance_R_G_B_IR.tiff",codes,photometric="minisblack")
    tifffile.imwrite(out/"proxy_validation_error_scale.tiff",errors.astype(np.float32),photometric="minisblack")
    # All three provenance masks are shown separately; do not hide uncertainty.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap=ListedColormap(["#202020","#27ae60","#f1c40f","#e67e22","#7c62b6"]);norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5,4.5],5)
    fig,ax=plt.subplots(2,4,figsize=(13,6),layout="constrained")
    for i,ch in enumerate(CHANNELS):
        a=ax[0,i].imshow(np.where(codes[...,i]>0,ref[...,i],np.nan),cmap="gray",vmin=0,vmax=.7);ax[0,i].set_title(ch+" reference (relative)")
        p=ax[1,i].imshow(codes[...,i],cmap=cmap,norm=norm);ax[1,i].set_title(ch+" provenance")
        for aa in ax[:,i]:aa.axis("off")
    fig.colorbar(p,ax=ax[1,:],ticks=[0,1,2,3,4],orientation="horizontal",shrink=.75,label="0 invalid | 1 directly measured | 2 proxy in support | 3 extrapolated proxy | 4 censor-limited bound")
    fig.savefig(out/"reference_provenance.png",dpi=150);plt.close(fig)
    with (out/"physics_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["training_reference","method","measured_test_tiles","regions","R_rmse","G_rmse","B_rmse","IR_rmse","RGB_rmse","NDVI_rmse","pooled_NDVI","NDVI_count","score"])
        for mode,models in evaluation["outcomes"].items():
            for name,detail in models.items():
                m=detail["direct_test"];w.writerow([mode,name,m["pooled"]["n"],m["regions"],*m["region_mean_rmse"],m["region_mean_rgb_rmse"],m["region_mean_ndvi_rmse"],m["pooled"]["ndvi_rmse"],m["pooled"]["ndvi_n"],m["region_mean_score"]])
        for mode,models in partial["outcomes"].items():
            for name,detail in models.items():
                m=detail["direct_test"];w.writerow([mode,name,m["pooled"]["n"],m["regions"],*m["region_mean_rmse"],m["region_mean_rgb_rmse"],m["region_mean_ndvi_rmse"],m["pooled"]["ndvi_rmse"],m["pooled"]["ndvi_n"],m["region_mean_score"]])
    # Compare on common direct mask, and report the best fixed candidate per
    # training mode retrospectively. The renders are all-region fits, not test.
    items=[("Reference",ref)]
    for mode in ("direct","supported"):
        best=min(evaluation["outcomes"][mode],key=lambda k:evaluation["outcomes"][mode][k]["direct_test"]["region_mean_score"])
        model=evaluation["candidate_models_all_regions"][mode][best]
        items.append((f"{mode}: {best}",x@model["A"]+model["b"]))
    best=min(partial["outcomes"]["partial_censored"],key=lambda k:partial["outcomes"]["partial_censored"][k]["direct_test"]["region_mean_score"])
    model=partial["candidate_models_all_regions"]["partial_censored"][best]
    items.append((f"partial censored: {best}",x@model["A"]+model["b"]))
    fig,ax=plt.subplots(2,len(items),figsize=(15,7),layout="constrained")
    for i,(title,c) in enumerate(items):
        ax[0,i].imshow(preview(c,masks["direct"]));ax[0,i].set_title(title)
        n=ndvi_false_color(ndvi(c),-.2,.7);n[~masks["direct"]]=0;ax[1,i].imshow(n);ax[1,i].set_title("NDVI")
        for aa in ax[:,i]:aa.axis("off")
    fig.suptitle("Illustrative all-region fits on common directly measured mask; black = excluded")
    fig.savefig(out/"physics_comparison.png",dpi=150);plt.close(fig)
    # Deployment-style tile inference needs only DB850. These renderings cover
    # additional areas lacking reference evidence; do not call those validated.
    models=partial["candidate_models_all_regions"]
    fig,ax=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for i,(mode,method) in enumerate((("partial_measured","IR_subtract"),("partial_measured","ridge_4x4"),("partial_censored","IR_subtract"))):
        model=models[mode][method];pred=x@model["A"]+model["b"]
        tifffile.imwrite(out/f"DB_{mode}_{method}_R_G_B_IR.tiff",np.where(db_valid[...,None],pred,np.nan).astype(np.float32),photometric="minisblack")
        ax[0,i].imshow(preview(pred,db_valid));ax[0,i].set_title(f"{mode}: {method}")
        ndi_valid=db_valid&(pred[...,0]>=0)&(pred[...,3]>=0)&((pred[...,0]+pred[...,3])>.02)
        c=ndvi_false_color(ndvi(pred),-.2,.7);c[~ndi_valid]=0;ax[1,i].imshow(c);ax[1,i].set_title("NDVI (display -0.2 to 0.7)")
        for aa in ax[:,i]:aa.axis("off")
    fig.suptitle("DB850-only inference — experimental, unvalidated outside reference coverage")
    fig.savefig(out/"DB_only_reconstructions.png",dpi=150);plt.close(fig)
    print("Output:",out,"common coverage:",report["whole_grid_common_coverage"])
    for ch,d in details.items():print(ch,d["aligned_code_counts"],"heldout bright proxy RMSE",d["heldout_proxy_test"]["bright_supported_high"]["rmse_dn"])
    for mode,models in evaluation["outcomes"].items():print(mode,[(k,round(v["direct_test"]["region_mean_score"],4)) for k,v in models.items()])
    for mode,models in partial["outcomes"].items():print(mode,[(k,round(v["direct_test"]["region_mean_score"],4)) for k,v in models.items()])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path(__file__).with_name("tile_config.yaml"))
    p.add_argument("--raw-dir",type=Path,default=Path(r"C:\Users\jayal\droid-data\raw"))
    p.add_argument("--out",type=Path,default=ROOT/"outputs/experiments/narrowband_reconstruction/physics_v3")
    p.add_argument("--black-dn",type=float)
    args=p.parse_args();cfg=yaml.safe_load(args.config.read_text());run(cfg,args.raw_dir,args.out,cfg["black_dn"] if args.black_dn is None else args.black_dn)


if __name__=="__main__":main()
