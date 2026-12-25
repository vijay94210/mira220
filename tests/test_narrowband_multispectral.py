import numpy as np
from experiments.narrowband_reconstruction.multispectral_run import (
    adjust_labels, remix_reference, unmix_reference, posthoc_matrix, index_values, stats,
)


def test_leakage_roundtrip_and_neutral_panel():
    x=np.array([[.2,.3,.1,.6],[.3,.3,.3,.3]],np.float32)
    f=np.array([.08,.06,.01])
    observed=remix_reference(x,f)
    np.testing.assert_allclose(unmix_reference(observed,f),x,atol=1e-7)
    np.testing.assert_allclose(observed[1],x[1],atol=1e-7)


def test_no_proxy_no_negative_or_missing_target():
    y=np.array([[.01,.3,.3,.7],[.2,.3,.4,.6],[.2,.3,.4,.6]],np.float32)
    code=np.array([[1,1,1,1],[1,2,1,1],[1,1,1,0]],np.uint8)
    out,valid=adjust_labels(y,code,np.array([.08,.06,.01]))
    assert valid[0,0]==0 and np.isnan(out[0,0])
    assert valid[1,1]==0 and np.isnan(out[1,1])
    assert not valid[2].any()
    assert out[0,3]==y[0,3]


def test_posthoc_ccf_equivalence():
    x=np.array([[.2,.4,.3,.6],[.7,.8,.6,.4]],np.float32); a=np.arange(16).reshape(4,4)*.02; b=np.array([.1,.2,.05,.1]);f=np.array([.08,.06,.01])
    new_a,new_b=posthoc_matrix(a,b,f)
    np.testing.assert_allclose(x@new_a+new_b,unmix_reference(x@a+b,f),atol=1e-7)


def test_index_formulas_and_invalid_denominator():
    x=np.array([[.1,.2,.05,.5],[0,0,0,0],[.1,.2,-.05,.5],[.1,.2,.30,.5]],np.float32)
    idx=index_values(x)
    for k,v in {'GLI':(.4-.1-.05)/(.4+.1+.05),'ExG':.25,'VARI':.1/.25,'NDVI':.4/.6,'GNDVI':.3/.7,'ENDVI':(.5+.2-.1)/(.5+.2+.1),'EVI':2.5*.4/(.5+.6-.375+1)}.items():
        np.testing.assert_allclose(idx[k][0],v,atol=1e-6)
    assert np.isnan(idx['NDVI'][1])
    assert idx['ExG'][1]==0
    assert np.isnan(idx['GLI'][2]) and np.isfinite(idx['NDVI'][2])
    assert np.isnan(idx['VARI'][3])


def test_metrics_equal_region_weighting():
    m=stats([(np.zeros(1),np.ones(1)),(np.zeros(9),np.zeros(9))])
    assert m['n']==10 and m['regions']==2
    np.testing.assert_allclose(m['region_rmse'],.5)
    np.testing.assert_allclose(m['rmse'],np.sqrt(.1))
