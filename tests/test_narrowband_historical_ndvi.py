import numpy as np
import pytest

pytest.importorskip("scipy")
from experiments.narrowband_reconstruction.historical_ndvi_run import old_ccm_cube, difference_metrics
from experiments.narrowband_reconstruction.fullres_run import ndvi_linear


def test_ccm_uses_row_vector_orientation_and_leaves_ir_unchanged():
    rgb = np.array([[[1000, 500, 700]]], dtype=np.uint16)
    ir = np.array([[2000]], dtype=np.uint16)
    matrix = np.array([[1, .2, -.1], [.3, 1, 0], [-.2, .4, 1]])
    cube = old_ccm_cube(rgb, ir, matrix)
    np.testing.assert_allclose(cube[..., :3], rgb / 4095. @ matrix, atol=1e-7)
    np.testing.assert_allclose(cube[..., 3], ir / 4095., atol=1e-7)


def test_old_ccm_negative_red_remains_undefined_in_ndvi():
    rgb = np.array([[[100, 1000, 500]]], dtype=np.uint16)
    matrix = np.eye(3); matrix[1, 0] = -1
    cube = old_ccm_cube(rgb, np.array([[2000]], np.uint16), matrix)
    assert cube[0, 0, 0] < 0
    assert np.isnan(ndvi_linear(cube)[0, 0])


def test_agreement_bias_is_new_minus_old_and_uses_common_mask():
    a = np.array([.2, .4, .9]); b = np.array([.3, .6, -.5])
    m = difference_metrics(a, b, np.array([True, True, False]))
    assert m["n"] == 2
    assert m["mean_bias"] == pytest.approx(.15)
    assert m["mae"] == pytest.approx(.15)
    assert m["pearson"] == pytest.approx(1.)
