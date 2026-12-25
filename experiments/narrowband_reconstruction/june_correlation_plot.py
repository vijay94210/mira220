"""Plot registered June MAPIR versus new ridge NDVI on shared tray support."""
from __future__ import annotations

import csv
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import tifffile

from mira220.comparison import block_regression_values, regression_metrics
from .june_gold_check import aggregate
from .tile_run import ROOT, write_json


def run(out):
    rows = json.loads((out/'june_MAPIR_report.json').read_text())['results']
    pairs = []
    for row in rows:
        label = row['capture']
        dest = out/label
        gold = tifffile.imread(dest/'MAPIR_aligned_NDVI.tiff')
        pred = aggregate(tifffile.imread(dest/'native_ridge_NDVI.tiff'))
        valid = tifffile.imread(dest/'MAPIR_common_tray_mask.tiff').astype(bool)
        x,y = block_regression_values(gold,pred,valid,block_size=8)
        expected = row['tray_32px']['native_ridge']
        assert len(x) == expected['n']
        assert np.isclose(np.sqrt(np.mean((y-x)**2)),expected['rmse'],atol=1e-6)
        pairs.append((label,x,y))
    colors = {'04':'#3578b5','05':'#d28b26','06':'#26966b'}
    all_x = np.concatenate([x for _,x,y in pairs]); all_y = np.concatenate([y for _,x,y in pairs])
    low = min(-.15, float(min(all_x.min(),all_y.min()))-.025)
    high = max(.8, float(max(all_x.max(),all_y.max()))+.025)
    limits = [np.floor(low*10)/10,np.ceil(high*10)/10]
    fig,axes = plt.subplots(2,2,figsize=(10.5,10),layout='constrained',sharex=True,sharey=True)
    output = {}
    for ax,(title,days) in zip(axes.ravel(), [('All 11 matched captures', ('04','05','06')),('June 4 | calibration day',('04',)),('June 5',('05',)),('June 6',('06',))]):
        selected = [(l,x,y) for l,x,y in pairs if l[8:10] in days]
        gx=np.concatenate([x for _,x,y in selected]); gy=np.concatenate([y for _,x,y in selected])
        m=regression_metrics(gx.astype(np.float64),gy.astype(np.float64)); output[title]=m
        for day in days:
            match=[(x,y) for l,x,y in selected if l[8:10]==day]
            ax.scatter(np.concatenate([x for x,y in match]),np.concatenate([y for x,y in match]),s=7,color=colors[day],alpha=.24,edgecolors='none',label=f'June {int(day)}',rasterized=True)
        ax.plot(limits,limits,'--',color='#464646',lw=1.5,label='1:1 agreement')
        ax.plot(limits,np.array(limits)*m['slope']+m['intercept'],color='#b32940',lw=2,label='Linear fit')
        ax.set(xlim=limits,ylim=limits,aspect='equal',title=title)
        ax.grid(color='#b0b0b0',alpha=.22)
        ax.text(.04,.96,f"r = {m['pearson_correlation']:.3f}\nRMSE = {m['rmse']:.3f}\nBias = {m['mean_bias']:+.3f}\ny = {m['slope']:.3f}x {m['intercept']:+.3f}\nn = {len(gx):,} blocks",transform=ax.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.94,edgecolor='#dddddd',boxstyle='round,pad=.4'))
        if len(days)>1: ax.legend(loc='lower right',fontsize=8,markerscale=2,framealpha=.95)
    fig.supxlabel('MAPIR reference NDVI',fontsize=12)
    fig.supylabel('Mira220 new native ridge NDVI',fontsize=12)
    fig.suptitle('MAPIR vs new native ridge NDVI | June 2026\n32 x 32 RAW-pixel block averages; shared vegetation tray support',fontsize=14)
    fig.savefig(out/'june_MAPIR_vs_native_ridge_correlation.png',dpi=175)
    plt.close(fig)
    write_json(out/'june_MAPIR_vs_native_ridge_correlation.json',output)
    with (out/'june_MAPIR_vs_native_ridge_points.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['capture','MAPIR_NDVI','native_ridge_NDVI'])
        for l,x,y in pairs: w.writerows((l,float(a),float(b)) for a,b in zip(x,y))
    for k,m in output.items(): print(k,m)


if __name__=='__main__':
    run(ROOT/'outputs/experiments/narrowband_reconstruction/june_ndvi_v1')
