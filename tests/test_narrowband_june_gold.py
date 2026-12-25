import numpy as np
from experiments.narrowband_reconstruction.june_gold_check import aggregate, gold_ndvi, metrics_on_region, select_pair


def test_aggregate_preserves_full_grid_means():
    a = np.arange(64).reshape(8,8)
    np.testing.assert_array_equal(aggregate(a), [[13.5,17.5],[45.5,49.5]])


def test_gold_ndvi_and_common_block_metrics():
    rgn = np.zeros((16,16,3),np.float32)
    rgn[...,0] = .2
    rgn[...,2] = .6
    gold = gold_ndvi(rgn)
    np.testing.assert_allclose(gold,.5,atol=1e-7)
    mask = np.ones_like(gold,bool)
    mask[:8,:8] = False
    pred = gold+.1
    pred[:8,:8] = -.9
    m = metrics_on_region(gold,{'model':pred},mask)['model']
    assert m['n']==3
    np.testing.assert_allclose(m['mean_bias'],.1,atol=1e-6)
    np.testing.assert_allclose(m['rmse'],.1,atol=1e-6)


def test_registration_chooses_identical_ir_not_reference_ndvi():
    rng = np.random.default_rng(10)
    raw = rng.random((80,80)).astype(np.float32)
    marker = np.array([[30,30],[40,30],[40,40],[30,40]],np.float32)
    roi = valid = np.ones_like(raw,bool)
    target = {'patches':[]}
    good = np.stack([raw*.3,raw*.6,raw],axis=-1)
    bad = np.stack([raw,raw,1-raw],axis=-1)
    best,_ = select_pair(raw,valid,marker,roi,[('bad',bad,marker),('good',good,marker)],target)
    assert best[0]['reference']=='good'
    assert best[0]['ir_correlation']>.99

