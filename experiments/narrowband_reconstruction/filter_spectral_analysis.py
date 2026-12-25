"""Summarize manufacturer filter curves; no fitted production changes.

Filter data: public typical MidOpt PDF tables, 10 nm spacing, sampled 2026-12-24.
Approximate QE samples are hand-read from the Mira220 DS000642 v9 figure 1,
not calibrated end-to-end camera response. Flat photon flux/leakage estimates
are sensitivity examples only, not usable scene-independent gain corrections.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .tile_run import ROOT, write_json

HERE=Path(__file__).resolve().parent/'filter_characteristics'
FILTERS=('BN450','BN532','BN630','BN850','DB850')
BANDS={'BN450':(400,490),'BN532':(490,580),'BN630':(580,700),'BN850':(780,930)}
COLORS={'BN450':'#1572bd','BN532':'#159450','BN630':'#c3313c','BN850':'#7f4699','DB850':'#272c39'}

# Approximate, manually read QE curve (fraction), nominal CFA photosite for
# each BN filter. These are used only for a flat-photon illustrative check.
QE_W=np.array([350,375,400,425,450,475,500,525,550,575,580,590,600,625,650,675,700,725,750,775,800,825,850,875,900,925,950,975,1000,1025,1050,1075,1100])
QE={
'BN450':[.002,.015,.52,.67,.75,.70,.42,.18,.075,.04,.036,.03,.025,.03,.055,.08,.11,.09,.10,.15,.48,.55,.53,.49,.43,.36,.31,.24,.19,.12,.06,.03,.015],
'BN532':[.11,.12,.07,.025,.045,.29,.79,.83,.75,.61,.60,.51,.48,.21,.155,.224,.345,.315,.365,.42,.50,.54,.52,.49,.43,.37,.31,.25,.19,.12,.06,.03,.015],
'BN630':[.09,.13,.07,.025,.012,.018,.02,.035,.016,.05,.10,.66,.785,.77,.72,.674,.62,.64,.59,.58,.59,.57,.54,.49,.43,.37,.31,.25,.19,.12,.06,.03,.015],
'BN850':[.005,.016,.07,.03,.02,.02,.02,.02,.015,.036,.036,.034,.03,.03,.055,.08,.11,.09,.10,.15,.48,.55,.55,.49,.43,.37,.31,.25,.19,.12,.06,.03,.015]}


def main():
    data=np.genfromtxt(HERE/'midopt_typical_transmission.csv',delimiter=',',names=True)
    source_w=data['wavelength_nm']; w=np.arange(350,1101,dtype=float)
    t={n:np.interp(w,source_w[np.isfinite(data[n+'_percent'])],data[n+'_percent'][np.isfinite(data[n+'_percent'])])/100 for n in FILTERS}
    def integral(a,lo,hi):
        use=(w>=lo)&(w<=hi); return float(np.trapezoid(a[use],w[use]))
    results={}
    for k,(lo,hi) in BANDS.items():
        nominal=integral(t[k],lo,hi); total=integral(t[k],350,1100)
        db=integral(t['DB850'],lo,hi)
        q=np.interp(w,QE_W,QE[k]); response=q*t[k]
        q_total=integral(response,350,1100)
        q_vis=integral(response,lo,hi)
        q_nir=integral(response,700,1100)
        row={'main_window_nm':[lo,hi],'area_main_nm':nominal,'area_total_350_1100_nm':total,'DB850_area_same_window_nm':db,
             'DB_to_BN_flat_photon_filter_only_same_window_ratio':db/nominal,
             'DB_weighted_average_throughput_over_BN_main':integral(t['DB850']*t[k],lo,hi)/nominal,
             'main_lobe_centroid_nm':integral(w*t[k],lo,hi)/nominal,
             'NIR_700_1100_filter_area_nm':integral(t[k],700,1100),
             'nominal_QE_weighted_area_main_flat_photon':q_vis,
             'nominal_QE_weighted_area_outside_main_flat_photon_pct':100*(q_total-q_vis)/q_total,
             'nominal_QE_weighted_NIR_700_1100_flat_photon_pct':100*q_nir/q_total,
             'nominal_QE_weighted_DB_to_BN_same_window_flat_photon_ratio':integral(t['DB850']*q,lo,hi)/q_vis}
        results[k]=row
    # Illustrative relative red-band leakage from a 10:1 NIR:red reflectance
    # ratio. Use a flat photon spectrum and approximate QE, not actual spectra.
    r=results['BN630']; red_response=np.interp(w,QE_W,QE['BN630'])*t['BN630']
    red_nominal=integral(red_response,580,700); red_nir=integral(red_response,700,1100)
    example_red_contamination={str(g):float(g*red_nir/(red_nominal+g*red_nir)) for g in (1,3,5,10)}
    tile=json.loads((ROOT/'outputs/experiments/narrowband_reconstruction/tile_v1/tile_report.json').read_text())
    normalization={}
    for k,v in tile['normalization'].items():
        normalization[k]={'current_gain':v['gain'],'panels':v['panels'],'P4_only_ratio_to_current_gain':next(p['anchor']/p['nominal_dn']/v['gain'] for p in v['panels'] if p['patch']=='P4')}
        if 'P3_extrapolated_check_only' in v: normalization[k]['P3_extrapolated_check_only']=v['P3_extrapolated_check_only']
    out=ROOT/'outputs/experiments/narrowband_reconstruction/filter_characteristics'; out.mkdir(parents=True,exist_ok=True)
    write_json(out/'filter_characteristics_report.json',{'filters':results,'center_transmissions_percent':{k:{str(x):float(np.interp(x,w,t[k])*100) for x in [450,532,630,650,660,850,860,870,1000,1060,1100]} for k in FILTERS},'panel_normalization':normalization,'red_NIR_contamination_example_fraction':example_red_contamination,'note':'Vendor typical curves; flat photon illumination, approximate graph-read QE; main windows are illustrative partitions, not measured effective passbands.'})
    with (out/'filter_integrals.csv').open('w',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=['filter',*next(iter(results.values())).keys()]);dw.writeheader();dw.writerows({'filter':k,**r} for k,r in results.items())
    fig,axes=plt.subplots(2,1,figsize=(11,7.8),layout='constrained',sharex=True,gridspec_kw={'height_ratios':[1.2,1]})
    for k in FILTERS:
        axes[0].plot(w,t[k]*100,label=k,linewidth=2.2 if k=='DB850' else 1.9,color=COLORS[k],ls='--' if k=='DB850' else '-')
        axes[1].plot(w,np.maximum(t[k]*100,.01),lw=1.7,color=COLORS[k],ls='--' if k=='DB850' else '-')
    for a in axes:
        for x in [630,660,850]: a.axvline(x,color='#777777',lw=.8,ls=':')
        a.grid(alpha=.20); a.set_xlim(350,1100);a.set_ylabel('Transmission (%)')
    axes[0].set_ylim(-2,105);axes[0].legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.13),frameon=False)
    axes[0].annotate('MAPIR red peak\n660 nm',xy=(660,19.05),xytext=(705,45),arrowprops={'arrowstyle':'->','color':'#777777'},fontsize=10)
    axes[0].set_title('Full transmission curves',loc='left',fontsize=11,pad=8)
    axes[1].set_yscale('log');axes[1].set_ylim(.01,120);axes[1].set_xlabel('Wavelength (nm)');axes[1].set_title('Out-of-band leakage (log scale; zeros shown at 0.01%)',loc='left',fontsize=11)
    fig.suptitle('MidOpt typical transmission data | narrowband vs DB850',fontsize=15)
    fig.savefig(out/'midopt_filter_transmission.png',dpi=160);plt.close(fig)
    for k,row in results.items(): print(k,{a:round(b,3) if isinstance(b,float) else b for a,b in row.items()})
    print('Red leakage example',example_red_contamination)
    print('Panel P4 gain change',{k:round(v['P4_only_ratio_to_current_gain'],4) for k,v in normalization.items()})

if __name__=='__main__': main()
