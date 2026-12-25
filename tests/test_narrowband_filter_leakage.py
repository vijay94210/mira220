import numpy as np
from experiments.narrowband_reconstruction.filter_leakage_sensitivity import correct_ndvi_leakage, change_nir_red_gain


def test_hypothetical_leakage_transform_matches_band_formula():
    r=np.array([.1,.3,.45]); n=np.array([.5,.5,.45]); f=.08
    u=(n-r)/(n+r); rc=(r-f*n)/(1-f)
    np.testing.assert_allclose(correct_ndvi_leakage(u,f),(n-rc)/(n+rc))


def test_relative_gain_transform_matches_band_formula():
    r=np.array([.1,.3,.45]); n=np.array([.5,.5,.45]); k=1.0192
    u=(n-r)/(n+r)
    np.testing.assert_allclose(change_nir_red_gain(u,k),(k*n-r)/(k*n+r))
