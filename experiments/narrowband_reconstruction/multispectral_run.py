"""Reference leakage sensitivity and held-out four-channel/index validation.

No MAPIR targets in fitting or scoring. The existing panel normalization is
retained. Leakage-corrected labels are conditional spectral hypotheses, not
new measurements. Only directly measured aligned narrowband values are used.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import tifffile
import yaml
from PIL import Image

from mira220.imaging import patch_polygons
from .tile_run import ROOT, CHANNELS, tiles, roi_masks, detect, polygon_mask, write_json, preview
from .physics_run import fit_partial_channel
from .fullres_run import (native_interpolate, tile_average, support_mask, reduce_support,
                         fold_partial, apply_frozen, repeat_tiles, display_rgb)

# From previous manufacturer curve / approximate QE sensitivity analysis.
# Rounded values fixed before inspecting the current experiment; NIR is kept.
FRACTIONS = {'half':np.array([.04,.03,.005]), 'nominal':np.array([.08,.06,.01])}
INDEX_NAMES=('GLI','ExG','VARI','NDVI','GNDVI','ENDVI','EVI')
INDEX_BANDS={'GLI':(0,1,2),'ExG':(0,1,2),'VARI':(0,1,2),'NDVI':(0,3),
             'GNDVI':(1,3),'ENDVI':(1,2,3),'EVI':(0,2,3)}
METHODS=('old_ridge','old_IR_subtract','ridge_posthoc','refit_ridge','refit_IR_subtract','refit_fullres_ridge','refit_fullres_ridge_low_alpha','refit_hybrid_constrained_IR','refit_hybrid_gain_IR')
DISPLAY_NAMES={'old_ridge':'Existing ridge','old_IR_subtract':'Existing IR subtraction','ridge_posthoc':'Existing ridge + leakage transform',
               'refit_ridge':'Refit ridge','refit_IR_subtract':'Refit constrained IR subtraction',
               'refit_fullres_ridge':'Refit native-resolved ridge','refit_fullres_ridge_low_alpha':'Refit native-resolved ridge (lower penalty)', 'refit_hybrid_constrained_IR':'Refit ridge RGB + constrained IR', 'refit_hybrid_gain_IR':'Refit ridge RGB + IR gain'}
# Fixed candidates, not independently optimized hyperparameters.


def unmix_reference(observed, f):
    """From observed VIS=(1-f)*VIS_clean+f*NIR, assumed NIR proxy."""
    dest=observed.astype(np.float32,copy=True)
    dest[...,:3]=(observed[...,:3]-observed[...,3,None]*f)/(1-f)
    return dest


def remix_reference(clean,f):
    dest=clean.astype(np.float32,copy=True)
    dest[...,:3]=clean[...,:3]*(1-f)+clean[...,3,None]*f
    return dest


def adjust_labels(ref, codes, f):
    """No proxy or clipped reference enters fit; retain direct IR separately.

    A negative result invalidates the conditional target, never becomes zero.
    Do not manufacture missing visible values from IR alone.
    """
    direct=(codes==1)&np.isfinite(ref)&(ref>=0)
    clean=unmix_reference(ref,f)
    admissible=direct.copy()
    admissible[...,:3]&=direct[...,3,None]
    admissible&=np.isfinite(clean)&(clean>=0)
    return np.where(admissible,clean,np.nan).astype(np.float32),admissible.astype(np.uint8)


def fit_labels(x, valid, reference, code, regions, excluded, method='ridge_4x4',alpha=.01):
    A=np.zeros((4,4));b=np.zeros(4);counts={}
    for j,ch in enumerate(CHANNELS):
        xx=[];yy=[];ww=[]
        for name,r in regions.items():
            if name==excluded:continue
            m=r&valid&(code[...,j]==1)&np.isfinite(reference[...,j])
            n=int(m.sum())
            if n<10:continue
            xx.append(x[m]); yy.append(reference[...,j][m]); ww.append(np.full(n,1/n))
        xa,ya,wa=np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)
        A[:,j],b[j],_=fit_partial_channel(xa,ya,np.ones(len(ya),np.uint8),wa,j,method,alpha)
        counts[ch]=len(ya)
    return A,b,counts


def posthoc_matrix(A,b,f):
    transform=np.eye(4)
    for j,a in enumerate(f):
        transform[j,j]=1/(1-a);transform[3,j]=-a/(1-a)
    return A@transform,b@transform


def index_values(cube):
    r,g,b,n=np.moveaxis(cube,-1,0)
    valid={k:np.all(np.isfinite(cube[...,list(cols)])&(cube[...,list(cols)]>=0),axis=-1) for k,cols in INDEX_BANDS.items()}
    def ratio(k,num,den,minimum=.02):
        return np.divide(num,den,out=np.full(r.shape,np.nan,np.float32),where=valid[k]&np.isfinite(den)&(den>minimum))
    return {'GLI':ratio('GLI',2*g-r-b,2*g+r+b),'ExG':np.where(valid['ExG'],2*g-r-b,np.nan).astype(np.float32),
            'VARI':ratio('VARI',g-r,g+r-b),'NDVI':ratio('NDVI',n-r,n+r),'GNDVI':ratio('GNDVI',n-g,n+g),
            'ENDVI':ratio('ENDVI',n+g-2*b,n+g+2*b),'EVI':ratio('EVI',2.5*(n-r),n+6*r-7.5*b+1,minimum=.05)}


def stats(pairs):
    pairs=[(x.astype(float),y.astype(float)) for x,y in pairs if len(x)]
    if not pairs:return {'n':0,'regions':0,'region_rmse':None,'rmse':None,'bias':None,'r':None,'slope':None,'intercept':None}
    x=np.concatenate([a for a,b in pairs]);y=np.concatenate([b for a,b in pairs]);d=y-x
    rmse=[np.sqrt(np.mean((b-a)**2)) for a,b in pairs]
    r=float(np.corrcoef(x,y)[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else None
    slope,intercept=np.polyfit(x,y,1) if len(x)>1 and x.std()>1e-8 else (None,None)
    return {'n':len(x),'regions':len(pairs),'region_rmse':float(np.mean(rmse)),'rmse':float(np.sqrt(np.mean(d*d))),
            'bias':float(d.mean()),'r':r,'slope':slope,'intercept':intercept,'mae':float(np.abs(d).mean())}


def channel_metrics(items, key, ref_key='target', pred_key='predictions'):
    return {ch:stats([(a[ref_key][...,j],a[pred_key][key][...,j]) for a in items]) for j,ch in enumerate(CHANNELS)}


def index_metrics(items, ref_key='target', pred_key='predictions'):
    result={key:{} for key in METHODS};cover={}
    paired=[]
    for a in items:
        true=index_values(a[ref_key]); pp={k:index_values(a[pred_key][k]) for k in METHODS}
        paired.append((a['region'],true,pp))
    for name in INDEX_NAMES:
        pairs={k:[] for k in METHODS}; counts={k:0 for k in METHODS}; ref_n=0;common_n=0
        for region,true,pp in paired:
            x=true[name];valid=np.isfinite(x);ref_n+=int(valid.sum());common=valid.copy()
            for k in METHODS:
                ok=np.isfinite(pp[k][name]);counts[k]+=int((valid&ok).sum());common&=ok
            common_n+=int(common.sum())
            for k in METHODS:pairs[k].append((x[common],pp[k][name][common]))
        cover[name]={'reference_defined':ref_n,'common_defined':common_n,'per_method_defined':counts}
        for k in METHODS:result[k][name]=stats(pairs[k])
    return result,cover,paired


def evaluate_case(f,ref,codes,regions,db_valid,safe,tile_x,full_tile,baseline,test_names):
    clean,clean_codes=adjust_labels(ref,codes,f)
    # All models evaluated on the same complete direct and corrected-positive
    # references, within the same named outer ROIs, with valid RAW neighborhoods.
    common=safe&(codes==1).all(-1)&(clean_codes==1).all(-1)
    names=[n for n in test_names if (common&regions[n]).sum()>=20]
    def models(excluded):
        old=baseline[excluded]
        post=posthoc_matrix(*old['old_ridge'][:2],f)
        ridge=fit_labels(tile_x,db_valid,clean,clean_codes,regions,excluded)
        constrained=fit_labels(tile_x,db_valid,clean,clean_codes,regions,excluded,'IR_subtract',.001)
        # Original full-resolution benchmark favored constrained and independent
        # gain IR heads. Retain ridge visible outputs and compare those heads
        # separately; no optimization against indices or MAPIR.
        hybrid_a,hybrid_b=ridge[0].copy(),ridge[1].copy()
        hybrid_a[:,3]=constrained[0][:,3];hybrid_b[3]=constrained[1][3]
        num=den=0.;n_sum=0
        for region,roi in regions.items():
            if region==excluded:continue
            m=roi&safe&(clean_codes[...,3]==1)
            if m.sum()<10:continue
            x=full_tile[...,3][m].astype(float);y=clean[...,3][m].astype(float)
            num+=np.mean(x*y);den+=np.mean(x*x);n_sum+=int(m.sum())
        gain_a,gain_b=ridge[0].copy(),ridge[1].copy()
        gain_a[:,3]=[0,0,0,max(num/den,0.)];gain_b[3]=0.
        return {'old_ridge':old['old_ridge'],'old_IR_subtract':old['old_IR_subtract'],
                'ridge_posthoc':(*post,old['old_ridge'][2]),
                'refit_ridge':ridge,'refit_IR_subtract':constrained,
                'refit_fullres_ridge':fit_labels(full_tile,safe,clean,clean_codes,regions,excluded),
                'refit_fullres_ridge_low_alpha':fit_labels(full_tile,safe,clean,clean_codes,regions,excluded,alpha=.001),
                'refit_hybrid_constrained_IR':(hybrid_a,hybrid_b,{**ridge[2],'IR':constrained[2]['IR']}),
                'refit_hybrid_gain_IR':(gain_a,gain_b,{**ridge[2],'IR':n_sum})}
    items=[];folds={}; expanded={k:{c:[] for c in CHANNELS} for k in METHODS}
    for name in names:
        mods=models(name);folds[name]=mods;m=common&regions[name]
        pred={k:apply_frozen(full_tile[m],*mods[k][:2]) for k in METHODS}
        observed_pred={k:(p if k.startswith('old_') else remix_reference(p,f)) for k,p in pred.items()}
        items.append({'region':name,'mask':m,'target':clean[m],'observed':ref[m],'predictions':pred,'observed_predictions':observed_pred})
        # Channel-specific partial direct validation: do not demand all other
        # channels (notably clipped green), but keep all methods on same sites.
        for j,ch in enumerate(CHANNELS):
            z=safe&regions[name]&(clean_codes[...,j]==1)
            for k in METHODS:expanded[k][ch].append((clean[...,j][z],apply_frozen(full_tile[z],*mods[k][:2])[:,j]))
    ch={k:channel_metrics(items,k) for k in METHODS}
    raw_check={k:channel_metrics(items,k,'observed','observed_predictions') for k in METHODS}
    expanded_m={k:{c:stats(vals) for c,vals in pairs.items()} for k,pairs in expanded.items()}
    ind,coverage,index_pairs=index_metrics(items)
    measured_ind,measured_cover,_=index_metrics(items,'observed','observed_predictions')
    final=models(None)
    result={'fractions_R_G_B':f,'direct_reference_counts':{c:int((clean_codes[...,j]==1).sum()) for j,c in enumerate(CHANNELS)},
            'negative_or_missing_after_adjustment_counts':{c:int(((codes[...,j]==1)&(clean_codes[...,j]!=1)).sum()) for j,c in enumerate(CHANNELS)},
            'test_counts':{a['region']:int(a['mask'].sum()) for a in items},'channels_adjusted':ch,'channels_observed_forward_check':raw_check,
            'channels_adjusted_partial_direct':expanded_m,'indices_adjusted':ind,'indices_adjusted_coverage':coverage,
            'indices_observed_forward_check':measured_ind,'indices_observed_coverage':measured_cover,
            'all_region_models':{k:{'A':a,'b':b,'training_counts':n} for k,(a,b,n) in final.items()},
            'fold_models':{r:{k:{'A':a,'b':b,'training_counts':n} for k,(a,b,n) in m.items()} for r,m in folds.items()}}
    return result,items,index_pairs,clean,clean_codes,final


def write_metric_csv(out, results):
    with (out/'channel_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['hypothesis','reference','method','channel','n','regions','region_rmse','pooled_rmse','bias','pearson','slope','intercept'])
        for case,result in results.items():
            for target in ('channels_adjusted','channels_observed_forward_check','channels_adjusted_partial_direct'):
                for k,channels in result[target].items():
                    for ch,m in channels.items():w.writerow([case,target,k,ch,*[m[x] for x in ('n','regions','region_rmse','rmse','bias','r','slope','intercept')]])
    with (out/'index_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['hypothesis','reference','method','index','n','regions','region_rmse','pooled_rmse','bias','pearson','slope','intercept'])
        for case,result in results.items():
            for target in ('indices_adjusted','indices_observed_forward_check'):
                for k,indices in result[target].items():
                    for name,m in indices.items():w.writerow([case,target,k,name,*[m[x] for x in ('n','regions','region_rmse','rmse','bias','r','slope','intercept')]])


def scatter_channels(out,items,result,new_key,observed=False):
    fig,axes=plt.subplots(2,2,figsize=(10,9.3),layout='constrained')
    target='observed' if observed else 'target'; pred='observed_predictions' if observed else 'predictions'
    metrics=result['channels_observed_forward_check' if observed else 'channels_adjusted']
    for j,(ch,ax) in enumerate(zip(CHANNELS,axes.flat)):
        x=np.concatenate([i[target][:,j] for i in items]);
        series=[('old_ridge','#888888','Existing ridge'),('ridge_posthoc','#d39127','Post-transform'),(new_key,'#137f9e','Refit candidate')]
        ys={k:np.concatenate([i[pred][k][:,j] for i in items]) for k,_,_ in series}
        low=min(0.,float(min(x.min(),*[y.min() for y in ys.values()]))-.015)
        high=max(.2,float(max(x.max(),*[y.max() for y in ys.values()]))+.015)
        for k,color,label in series:
            m=metrics[k][ch];ax.scatter(x,ys[k],s=11,alpha=.30,color=color,label=f'{label} (RMSE {m["rmse"]:.3f})',edgecolors='none')
        m=metrics[new_key][ch]
        ax.plot([low,high],[low,high],'k--',lw=1);ax.plot([low,high],np.array([low,high])*m['slope']+m['intercept'],color='#137f9e',lw=1.6)
        ax.set(xlim=(low,high),ylim=(low,high),aspect='equal',title=ch);ax.grid(alpha=.18);ax.legend(loc='lower right',fontsize=8)
        ax.text(.04,.96,f'Refit r = {m["r"]:.3f}\nRefit slope = {m["slope"]:.3f}\nn = {len(x):,}',transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='#ddd',alpha=.85))
    fig.supxlabel('Measured narrowband reference' if observed else 'Hypothetical leakage-adjusted narrowband reference')
    fig.supylabel('Predicted channel (remixed to observed band space)' if observed else 'Predicted linear channel')
    fig.suptitle('Held-out R/G/B/IR | measured narrowband consistency check' if observed else 'Held-out R/G/B/IR | conditional leakage-adjusted references',fontsize=14)
    fig.savefig(out/('observed_band_correlation.png' if observed else 'channel_correlation.png'),dpi=150);plt.close(fig)


def scatter_indices(out,pairs,metrics,new_key):
    fig,axes=plt.subplots(2,4,figsize=(15,7.5),layout='constrained')
    for name,ax in zip(INDEX_NAMES,axes.flat):
        xx=[];ys={k:[] for k in METHODS}
        for _,true,pp in pairs:
            valid=np.isfinite(true[name])
            for k in METHODS:valid&=np.isfinite(pp[k][name])
            xx.append(true[name][valid])
            for k in METHODS:ys[k].append(pp[k][name][valid])
        x=np.concatenate(xx); data={k:np.concatenate(v) for k,v in ys.items()}
        if not len(x):ax.set_title(name+' | unavailable');continue
        low=min(x.min(),data['old_ridge'].min(),data[new_key].min());high=max(x.max(),data['old_ridge'].max(),data[new_key].max());pad=max(.02,(high-low)*.05)
        lo,hi=low-pad,high+pad
        for k,color,label in [('old_ridge','#888888','Existing'),(new_key,'#137f9e','Refit')]:
            m=metrics[k][name];ax.scatter(x,data[k],s=9,alpha=.30,color=color,label=f'{label} RMSE {m["rmse"]:.3f}',edgecolors='none')
        ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal',title=name);ax.grid(alpha=.18);ax.legend(loc='lower right',fontsize=7)
        m=metrics[new_key][name];ax.text(.04,.96,f'r = {m["r"]:.3f}\nn = {m["n"]}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='#ddd'))
    axes.flat[-1].axis('off');fig.supxlabel('Index calculated from conditional narrowband reference');fig.supylabel('Index calculated from reconstructed linear channels');fig.suptitle('Vegetation indices | held-out regions, common valid index support',fontsize=14)
    fig.savefig(out/'index_correlation.png',dpi=145);plt.close(fig)


def spatial_products(out,raw,full_x,ref,codes,clean,clean_codes,safe,full_support,final,new_key,measured,config):
    old=apply_frozen(full_x,*final['old_ridge'][:2]); new=apply_frozen(full_x,*final[new_key][:2])
    # Full arrays are predictions; unsupported neighborhoods remain separately
    # identifiable. Scientific output is masked, never display white-balanced.
    tifffile.imwrite(out/'new_R_G_B_IR.tiff',np.where(full_support[...,None],new,np.nan).astype(np.float32),photometric='minisblack')
    tifffile.imwrite(out/'input_support_mask.tiff',full_support.astype(np.uint8),photometric='minisblack')
    tifffile.imwrite(out/'reference_measured_R_G_B_IR.tiff',np.where(codes==1,ref,np.nan).astype(np.float32),photometric='minisblack')
    tifffile.imwrite(out/'reference_leakage_adjusted_R_G_B_IR.tiff',clean.astype(np.float32),photometric='minisblack')
    tifffile.imwrite(out/'reference_adjusted_valid_R_G_B_IR.tiff',clean_codes.astype(np.uint8),photometric='minisblack')
    for j,c in enumerate(CHANNELS):tifffile.imwrite(out/f'new_{c}.tiff',np.where(full_support,new[...,j],np.nan).astype(np.float32),photometric='minisblack')
    marker, *_=detect(measured,config['marker_id']);target=yaml.safe_load((ROOT/config['target']).read_text());polys=patch_polygons(marker,target)
    panel=repeat_tiles(polygon_mask(safe.shape,polys[3]))
    try:
        rgb,_=display_rgb(new,panel,full_support,contrast=True);Image.fromarray(rgb).save(out/'new_RGB_preview.png')
    except RuntimeError:
        Image.fromarray(preview(new,full_support)).save(out/'new_RGB_preview.png')
    old_t=tile_average(old);new_t=tile_average(new);observed=np.where(codes==1,ref,np.nan)
    fig,axes=plt.subplots(4,4,figsize=(12,10),layout='constrained')
    cmap=plt.colormaps['gray'].with_extremes(bad='#888888')
    for j,ch in enumerate(CHANNELS):
        z=safe&(clean_codes[...,j]==1)&(codes[...,j]==1)
        imgs=[np.where(z,im[...,j],np.nan) for im in (observed,clean,old_t,new_t)]
        hi=max(.15,float(np.nanpercentile(np.concatenate([a[z] for a in imgs]),99)))
        for ax,a,title in zip(axes[j],imgs,['Measured reference','Leakage-adjusted reference','Existing ridge','Refit candidate']):
            im=ax.imshow(a,cmap=cmap,vmin=0,vmax=hi);ax.set_title(f'{ch} | {title}',fontsize=9);ax.axis('off')
        fig.colorbar(im,ax=axes[j],shrink=.65,label='Linear relative signal')
    fig.suptitle('Matched channel maps | equal scale within each band | gray = unavailable');fig.savefig(out/'channel_comparison.png',dpi=135);plt.close(fig)
    ref_i=index_values(clean);old_i=index_values(old_t);new_i=index_values(new_t)
    # Index display ranges fixed from the reference and both predictions on
    # common validity only, using robust 1–99% limits; float TIFFs are unclipped.
    fig,axes=plt.subplots(len(INDEX_NAMES),3,figsize=(10,2.6*len(INDEX_NAMES)),layout='constrained')
    cmap=plt.colormaps['RdYlGn'].with_extremes(bad='#888888')
    full_indices=index_values(new)
    for row,name in enumerate(INDEX_NAMES):
        data=[ref_i[name],old_i[name],new_i[name]];m=safe&np.logical_and.reduce([np.isfinite(a) for a in data])
        combined=np.concatenate([a[m] for a in data]);lo,hi=np.percentile(combined,[1,99]) if len(combined) else (-1,1);hi=max(hi,lo+.01)
        for ax,a,title in zip(axes[row],data,['Adjusted reference','Existing ridge','Refit candidate']):
            im=ax.imshow(np.where(m,a,np.nan),cmap=cmap,vmin=lo,vmax=hi);ax.set_title(f'{name} | {title}',fontsize=9);ax.axis('off')
        fig.colorbar(im,ax=axes[row],shrink=.7,label=f'{name}')
        tifffile.imwrite(out/f'new_{name}.tiff',np.where(full_support,full_indices[name],np.nan).astype(np.float32),photometric='minisblack')
        tifffile.imwrite(out/f'reference_{name}.tiff',ref_i[name].astype(np.float32),photometric='minisblack')
    fig.suptitle('Vegetation index maps | matched reference support | display range shared within index');fig.savefig(out/'index_comparison.png',dpi=125);plt.close(fig)


def run(config,raw_path,previous,out):
    out.mkdir(parents=True,exist_ok=True)
    report=json.loads((previous/'physics_report.json').read_text());clip,black,scale=report['clip_dn'],report['black_dn'],report['input_scale_dn']
    raw=np.fromfile(raw_path,dtype='<u2').reshape(config['raw_shape']);measured,valid,_=tiles(raw,clip,black);db_valid=valid.all(-1);tile_x=measured.astype(np.float64)/scale
    full_support=support_mask(raw,clip,black);safe=reduce_support(full_support);full_x=native_interpolate(raw,black)/scale;full_tile=tile_average(full_x)
    ref=tifffile.imread(previous/'augmented_reference_R_G_B_IR.tiff');codes=tifffile.imread(previous/'reference_provenance_R_G_B_IR.tiff')
    regions=roi_masks(db_valid.shape,config['regions']);old_tests=report['evaluation']['direct_test_regions']
    base={}
    frozen=report['partial_label_evaluation']['candidate_models_all_regions']['partial_measured']
    for excluded in [None,*old_tests]:
        base[excluded]={}
        for k,method in [('old_ridge','ridge_4x4'),('old_IR_subtract','IR_subtract')]:
            a,b=fold_partial(tile_x,db_valid,ref,codes,regions,excluded,method)
            if excluded is None:
                np.testing.assert_allclose(a,frozen[method]['A'],atol=1e-5);np.testing.assert_allclose(b,frozen[method]['b'],atol=1e-5)
            base[excluded][k]=(a,b,{})
    results={};nominal=None
    for case,f in FRACTIONS.items():
        res,items,index_pairs,clean,clean_codes,final=evaluate_case(f,ref,codes,regions,db_valid,safe,tile_x,full_tile,base,old_tests);results[case]=res
        print(case,'test tiles',sum(res['test_counts'].values()),'regions',len(res['test_counts']),flush=True)
        for k in METHODS:
            rms=[res['channels_adjusted'][k][ch]['region_rmse'] for ch in CHANNELS]
            print(k,'channel region RMSE',np.round(rms,4),'mean',round(np.mean(rms),4),'measured-space',round(np.mean([res['channels_observed_forward_check'][k][ch]['region_rmse'] for ch in CHANNELS]),4),flush=True)
        if case=='nominal':nominal=(res,items,index_pairs,clean,clean_codes,final)
    res,items,pairs,clean,clean_codes,final=nominal
    # Four channels weighted equally; choose only among refits, not MAPIR or
    # vegetation index errors. This is retrospective choice, not blind test.
    refits=[k for k in METHODS if k.startswith('refit_')]
    scores={k:float(np.mean([res['channels_adjusted'][k][c]['region_rmse'] for c in CHANNELS])) for k in METHODS}
    chosen=min(refits,key=scores.get)
    write_metric_csv(out,results)
    write_json(out/'multispectral_report.json',{'hypotheses':results,'candidate_for_visualization':chosen,'nominal_equal_channel_RMSE':scores,
        'selected_model':res['all_region_models'][chosen], 'limits':'Same-scene leave-one-region-out predictions; corrected labels are conditional on approximate leakage fractions and use BN850 as broadband leakage proxy. No MAPIR reference used for fitting or evaluation; pre-existing panel anchors are provisional prior MAPIR-derived scalar averages. No production calibration changed. No actual corrected ground truth. Modal choice retrospective.'})
    # Save all held-out paired observations, for reproducible scatter/metrics.
    with (out/'heldout_channel_points.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['region','channel','measured_reference','adjusted_reference',*METHODS])
        for item in items:
            for j,ch in enumerate(CHANNELS):
                for i in range(len(item['target'])):w.writerow([item['region'],ch,item['observed'][i,j],item['target'][i,j],*[item['predictions'][k][i,j] for k in METHODS]])
    with (out/'heldout_index_points.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['region','index','adjusted_reference',*METHODS])
        for region,true,pp in pairs:
            for name in INDEX_NAMES:
                common=np.isfinite(true[name]);
                for k in METHODS:common&=np.isfinite(pp[k][name])
                for i in np.flatnonzero(common):w.writerow([region,name,true[name][i],*[pp[k][name][i] for k in METHODS]])
    print('Selected refit for visualization:',chosen,flush=True)
    scatter_channels(out,items,res,chosen);scatter_channels(out,items,res,chosen,observed=True);scatter_indices(out,pairs,res['indices_adjusted'],chosen)
    spatial_products(out,raw,full_x,ref,codes,clean,clean_codes,safe,full_support,final,chosen,measured,config)
    print('Outputs',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw-dir',type=Path,default=Path(r'C:\Users\jayal\droid-data\raw'));p.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/narrowband_reconstruction/multispectral_v1');p.add_argument('--previous',type=Path,default=ROOT/'outputs/experiments/narrowband_reconstruction/physics_v3')
    a=p.parse_args();cfg=yaml.safe_load(Path(__file__).with_name('tile_config.yaml').read_text());run(cfg,a.raw_dir/cfg['captures']['DB'],a.previous,a.out)

