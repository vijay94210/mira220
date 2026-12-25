import numpy as np
import pytest

pytest.importorskip("scipy")

from experiments.narrowband_reconstruction.physics_run import (
    align_estimate, fit_forward, fit_ir_subtraction, fit_partial_channel, predict_proxy,
    robust_affine, spatial_calibration_masks,
)


def test_robust_affine_recovers_known_response_with_outliers():
    x=np.linspace(100,1000,300)
    y=2.5*x-150
    y[::25]+=1000
    a,b=robust_affine(x,y)
    assert abs(a-2.5)<.02
    assert abs(b+150)<10


def test_proxy_support_extrapolation_and_censor_check():
    cube=np.array([[[1600,800,10,10],[2300,1200,10,10],
                    [3400,1600,10,10],[3500,800,10,10]]],float)
    valid=np.ones_like(cube,bool)
    models={1:{"slope":2.,"offset_dn":0.,"predictor_support_dn":[100.,1000.],"weight_error_dn":20.}}
    pred,code,_,_=predict_proxy(cube,valid,models,0,censor_check=True)
    np.testing.assert_array_equal(code,[[2,3,0,0]])
    np.testing.assert_allclose(pred[0,:2],[1600,2400])


def test_disagreement_rejects_inconsistent_proxy_estimates():
    cube=np.array([[[2000,1000,400,10]]],float)
    models={1:{"slope":2.,"offset_dn":0.,"predictor_support_dn":[100.,1200.],"weight_error_dn":20.},
            2:{"slope":2.,"offset_dn":0.,"predictor_support_dn":[100.,1200.],"weight_error_dn":20.}}
    _,code,_,_=predict_proxy(cube,np.ones_like(cube,bool),models,0,censor_check=False)
    assert code.item()==0


def test_proximate_underprediction_is_lower_bound_not_point_reference():
    cube=np.array([[[2050,1000,10,10]]],float)
    models={1:{"slope":2.,"offset_dn":0.,"predictor_support_dn":[100.,1200.],"weight_error_dn":50.}}
    v,code,_,_=predict_proxy(cube,np.ones_like(cube,bool),models,0,censor_check=True)
    assert code.item()==4
    assert v.item()==2050


def test_provenance_warp_does_not_label_proxy_as_direct():
    value=np.ones((6,6),np.float32);code=np.ones((6,6),np.uint8);code[2,2]=2;code[4,4]=0
    mat=np.array([[1,0,.5],[0,1,.5],[0,0,1]],float)
    v,p,_=align_estimate(value,code,np.zeros_like(value),mat,value.shape)
    assert np.all(p[2:4,2:4]==2)
    assert np.all(p[4:6,4:6]==0)
    np.testing.assert_allclose(v[p>0],1)


def test_spatial_calibration_masks_are_disjoint_and_exclude_model_rois():
    exclusion=np.zeros((100,100),bool);exclusion[20:45,20:45]=True
    masks=spatial_calibration_masks(exclusion.shape,exclusion)
    assert all(not np.any(m&exclusion) for m in masks.values())
    assert np.max(sum(m.astype(int) for m in masks.values()))<=1


def test_ir_subtraction_recovers_synthetic_constrained_matrix():
    rng=np.random.default_rng(245);x=rng.uniform(.2,.9,(300,4))
    A=np.diag([.8,.7,.6,.9]);A[3,:3]=[-.2,-.1,-.3];A[:3,3]=[-.05,-.03,-.04]
    b=np.array([.02,.04,.03,.06]);y=x@A+b
    aa,bb,_=fit_ir_subtraction(x,y,alpha=0.)
    np.testing.assert_allclose(aa,A,atol=1e-7);np.testing.assert_allclose(bb,b,atol=1e-7)


def test_forward_inverse_recovers_synthetic_narrowband_mixture():
    rng=np.random.default_rng(850);y=rng.uniform(.1,.6,(300,4))
    L=np.array([[1,.2,.1,.8],[.3,1,.2,.9],[.1,.2,1,1],[.2,.3,.2,1.]])
    M=L*np.array([.8,.7,.6,.9])[None,:];offset=np.array([.02,.04,.01,.03]);x=y@M.T+offset
    A,b,info=fit_forward(x,y,L,alpha=0.)
    np.testing.assert_allclose(info["forward_matrix"],M,atol=1e-7)
    np.testing.assert_allclose(x@A+b,y,atol=1e-7)


def test_censored_fit_does_not_force_predictions_to_lower_bounds():
    rng=np.random.default_rng(50);x=rng.uniform(.1,1.,(200,4))
    a=np.array([.8,.05,-.03,.1]);b=.02;y=x@a+b
    code=np.ones(len(y),np.uint8);code[100:]=4
    bounds=y.copy();bounds[100:]-=.08
    aa,bb,diagnostics=fit_partial_channel(x,bounds,code,np.ones(len(y)),0,"ridge_4x4",0.)
    np.testing.assert_allclose(aa,a,atol=1e-7);np.testing.assert_allclose(bb,b,atol=1e-7)
    assert diagnostics["lower_bounds"]==100
    assert diagnostics["lower_bound_violations"]==0
