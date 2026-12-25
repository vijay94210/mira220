"""Export the experimental matrix and supported full-resolution index overview."""
import json
import csv
import numpy as np
import tifffile
import yaml
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from PIL import Image
from .tile_run import ROOT, write_json
from .multispectral_run import INDEX_NAMES, DISPLAY_NAMES, stats


def run(out):
    report=json.loads((out/'multispectral_report.json').read_text()); key=report['candidate_for_visualization'];model=report['selected_model']
    info={'name':key,'status':'experimental, not production','input_channels':['R','G','B','IR'], 'output_channels':['R','G','B','IR'],
          'input_preprocessing':{'native_same_CFA_interpolation':'7x7 normalized tent, preserve observed sites','black_dn_assumed':0,'input_scale_dn':3500,'support_clip_dn':3500,'support_radius_raw_pixels':6},
          'matrix_convention':'output_row_vector = input_row_vector @ A + b; A rows are input channels, columns are output channels',
          'A':model['A'],'b':model['b'],'assumed_reference_leakage_fractions_R_G_B':[.08,.06,.01],
          'provenance':'One scene, DB850, partial direct narrowband targets with conditional leakage subtraction; pre-existing provisional panel anchors. Selected retrospectively on mean per-region per-channel RMSE. No MAPIR image fitting.',
          'warning':'Do not apply display white balance or gamma before index calculation; scientific mask is required. IR gain-only head is not a measured separation of visible leakage.'}
    (out/'hybrid_multispectral_model.yaml').write_text(yaml.safe_dump(info,sort_keys=False),encoding='utf-8')
    fig,axes=plt.subplots(2,4,figsize=(14,8),layout='constrained')
    axes.flat[0].imshow(Image.open(out/'new_RGB_preview.png'));axes.flat[0].set_title('RGB preview (display only)');axes.flat[0].axis('off')
    cmap=plt.colormaps['RdYlGn'].with_extremes(bad='#808080')
    for index,ax in zip(INDEX_NAMES,axes.flat[1:]):
        a=tifffile.imread(out/f'new_{index}.tiff');valid=np.isfinite(a);lo,hi=np.percentile(a[valid],[1,99]);hi=max(hi,lo+.01)
        im=ax.imshow(a,cmap=cmap,vmin=lo,vmax=hi);ax.set_title(f'{index} | {valid.mean():.1%} valid');ax.axis('off');fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.056,pad=.025)
    fig.suptitle('Full-resolution predictions | '+DISPLAY_NAMES[key]+'\nGray = invalid or saturated RAW neighborhoods; not necessarily zero index',fontsize=14)
    fig.savefig(out/'new_index_overview.png',dpi=155);plt.close(fig)


def material_analysis(out,key):
    """Exploratory stratification based only on existing ROI names."""
    with (out/'heldout_index_points.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    groups={'vegetation':lambda l:'board' not in l,'leaf_only':lambda l:'leaf' in l,'moss':lambda l:'moss' in l,'board':lambda l:'board' in l}
    res={}
    for group,condition in groups.items():
        res[group]={}
        for index in INDEX_NAMES:
            match=[r for r in rows if r['index']==index and condition(r['region'])];res[group][index]={}
            for model in ['old_ridge',key]:
                pairs=[]
                for region in sorted({r['region'] for r in match}):
                    points=[r for r in match if r['region']==region]
                    pairs.append((np.array([float(r['adjusted_reference']) for r in points]),np.array([float(r[model]) for r in points])))
                res[group][index][model]=stats(pairs)
    write_json(out/'index_vegetation_subset_metrics.json',res)
    fig,axes=plt.subplots(2,4,figsize=(15,7.5),layout='constrained')
    for index,ax in zip(INDEX_NAMES,axes.flat):
        points=[r for r in rows if r['index']==index];x=np.array([float(r['adjusted_reference']) for r in points]);y=np.array([float(r[key]) for r in points]);lo=min(x.min(),y.min());hi=max(x.max(),y.max());pad=max(.02,.05*(hi-lo));lo-=pad;hi+=pad
        for grp,color,label in [('leaf_only','#138457','Leaves'),('moss','#ab782b','Moss'),('board','#8491a1','Board')]:
            m=[r for r in points if groups[grp](r['region'])];metric=res[grp][index][key];ax.scatter([float(r['adjusted_reference']) for r in m],[float(r[key]) for r in m],s=11,alpha=.38,color=color,label=f'{label}: r {metric["r"]:.2f}',edgecolors='none')
        ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal',title=index);ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower right')
    axes.flat[-1].axis('off');fig.supxlabel('Index from conditional narrowband reference');fig.supylabel('Index from refit hybrid reconstruction');fig.suptitle('Exploratory index performance by material | leaves vs moss vs board',fontsize=14)
    fig.savefig(out/'index_by_material.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    out=ROOT/'outputs/experiments/narrowband_reconstruction/multispectral_v1'; run(out); material_analysis(out,json.loads((out/'multispectral_report.json').read_text())['candidate_for_visualization'])

