"""Fixed, illustrative red-reference leakage sensitivity on existing NDVI.

Assume panel-normalized original R=(1-f)*R_true+f*NIR, with NIR unchanged.
This is not an established model for the >700 nm leakage or a refit. A separate
P4-only gain sensitivity uses the existing panel DN, not MAPIR error tuning.
"""
import json
import numpy as np
import tifffile
from mira220.comparison import block_regression_values, regression_metrics
from .june_gold_check import aggregate
from .tile_run import ROOT, write_json


def correct_ndvi_leakage(u,f):
    return u/(1-f*(1+u))


def change_nir_red_gain(u,k):
    return ((k-1)+(k+1)*u)/((k+1)+(k-1)*u)


def main():
    out=ROOT/'outputs/experiments/narrowband_reconstruction/filter_characteristics'
    june=out.parent/'june_ndvi_v1'
    rows=json.loads((june/'june_MAPIR_report.json').read_text())['results']
    panels=json.loads((out/'filter_characteristics_report.json').read_text())['panel_normalization']
    k=panels['IR']['P4_only_ratio_to_current_gain']/panels['R']['P4_only_ratio_to_current_gain']
    fixed={'baseline':lambda u:u,'P4_only_gain_ratio':lambda u:change_nir_red_gain(u,k),'hypothetical_4pct_red_leak':lambda u:correct_ndvi_leakage(u,.04),'hypothetical_8pct_red_leak':lambda u:correct_ndvi_leakage(u,.08)}
    cases={name:[] for name in fixed}
    for row in rows:
        label=row['capture'];dest=june/label
        gold=tifffile.imread(dest/'MAPIR_aligned_NDVI.tiff')
        native=tifffile.imread(dest/'native_ridge_NDVI.tiff')
        mask=tifffile.imread(dest/'MAPIR_common_tray_mask.tiff').astype(bool)
        # Require all alternatives to be within physical NDVI range on the
        # same tiles; do not improve scores by selectively dropping points.
        preds={name:fn(native) for name,fn in fixed.items()}
        support=mask.copy()
        for p in preds.values(): support &= aggregate((np.isfinite(p)&(p>=-1)&(p<=1)).astype(np.float32))==1.
        for name,p in preds.items():
            x,y=block_regression_values(gold,aggregate(p),support,block_size=8)
            cases[name].append((label,x,y))
    stats={}
    for case,pairs in cases.items():
        stats[case]={}
        for group,days in [('all',('04','05','06')),('June_5_6',('05','06'))]:
            subset=[(x,y) for l,x,y in pairs if l[8:10] in days]
            gx=np.concatenate([x for x,y in subset]);gy=np.concatenate([y for x,y in subset]);m=regression_metrics(gx.astype(float),gy.astype(float))
            stats[case][group]=m
            print(case,group,m['valid_pixel_count'],'RMSE',round(m['rmse'],4),'bias',round(m['mean_bias'],4),'r',round(m['pearson_correlation'],4),'slope',round(m['slope'],4))
    write_json(out/'red_leakage_sensitivity.json',{'P4_relative_NIR_R_gain_ratio':k,'results':stats,'limitation':'Hypothetical constant leakage fractions and P4-only gain rescale applied to original NDVI, not corrected references/refitted model; no parameters selected on MAPIR. Broadband NIR leakage may not be represented by BN850; repeated scene views.'})

if __name__=='__main__':main()
