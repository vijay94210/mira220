"""Summarize completed June MAPIR analysis and create compact example montage."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import tifffile
from PIL import Image

from mira220.imaging import NDVI_COLORMAP
from .historical_ndvi_run import NAMES, map_preview
from .june_gold_check import LABELS, aggregate
from .tile_run import ROOT, write_json


def summarize(out):
    report=json.loads((out/'june_MAPIR_report.json').read_text())
    rows=report['results']
    result={}
    for name,days in [('June 4 (calibration day)',('04',)),('June 5',('05',)),('June 6',('06',)),('June 5–6',('05','06')),('All matched',('04','05','06'))]:
        subset=[row for row in rows if row['capture'][8:10] in days]
        result[name]={'captures':len(subset),'reference_mean':float(np.mean([r['tray_32px'][NAMES[0]]['reference_mean'] for r in subset])), 'models':{}}
        for k in NAMES:
            result[name]['models'][k]={}
            for region in ('tray_32px','tray_16px','full_frame_32px'):
                result[name]['models'][k][region]={m:float(np.mean([r[region][k][m] for r in subset])) for m in ('rmse','mae','mean_bias','pearson','model_mean')}
    write_json(out/'june_MAPIR_summary.json',result)
    examples=[next(r for r in rows if r['capture'][8:10]==day) for day in ('04','05','06')]
    fig,axs=plt.subplots(3,5,figsize=(13,7.8),layout='constrained')
    for axes,row in zip(axs,examples):
        dest=out/row['capture']
        ref=tifffile.imread(dest/'MAPIR_aligned_NDVI.tiff')
        mask=tifffile.imread(dest/'MAPIR_common_tray_mask.tiff').astype(bool)
        scene=cv2.resize(np.array(Image.open(dest/'scene_RGB_preview.png')),ref.shape[::-1],interpolation=cv2.INTER_AREA)
        images=[scene,map_preview(ref,mask),*[map_preview(aggregate(tifffile.imread(dest/f'{k}_NDVI.tiff')),mask) for k in NAMES]]
        m=row['tray_32px']
        for ax,im,title in zip(axes,images,['Mira scene',f'MAPIR\nMean {m[NAMES[0]]["reference_mean"]:.2f}',*[f'{name}\nRMSE {m[k]["rmse"]:.2f} | r {m[k]["pearson"]:.2f}' for name,k in zip(LABELS,NAMES)]]):
            ax.imshow(im); ax.set_title(title,fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        axes[0].set_ylabel(row['capture'][:10],fontsize=10)
    cmap=LinearSegmentedColormap.from_list('ndvi',[(p,tuple(c/255 for c in rgb)) for p,rgb in NDVI_COLORMAP])
    fig.colorbar(ScalarMappable(norm=Normalize(-.2,.7),cmap=cmap),ax=axs,orientation='horizontal',shrink=.53,pad=.02,label='NDVI (gray: outside common tray support)')
    fig.suptitle('June 2026 | representative first capture of each day | frozen model comparison against MAPIR',fontsize=13)
    fig.savefig(out/'june_MAPIR_examples.png',dpi=145); plt.close(fig)
    for name,r in result.items():
        print(name,r['captures'],'MAPIR',round(r['reference_mean'],3))
        for k,m in r['models'].items(): print(k,{a:round(v,3) for a,v in m['tray_32px'].items()},'16px RMSE',round(m['tray_16px']['rmse'],3),'full RMSE',round(m['full_frame_32px']['rmse'],3))

if __name__=='__main__':
    summarize(ROOT/'outputs/experiments/narrowband_reconstruction/june_ndvi_v1')
