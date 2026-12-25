import numpy as np
import pytest

pytest.importorskip("scipy")
from experiments.narrowband_reconstruction.fullres_run import (
    display_rgb, native_interpolate, ndvi_linear, reduce_support, support_mask,
    tile_average,
)
from experiments.narrowband_reconstruction.tile_run import CHANNELS, RAW_PATTERN


def test_native_cfa_interpolation_preserves_orientation_and_constant_channels():
    values = {"R": 900, "G": 1700, "B": 500, "IR": 1200}
    raw = np.tile(np.vectorize(values.get)(RAW_PATTERN), (5, 6)).astype(np.uint16)
    cube = native_interpolate(raw)
    assert cube.shape == (20, 24, 4)
    for i, ch in enumerate(CHANNELS):
        np.testing.assert_allclose(cube[..., i], values[ch], atol=1e-4)


def test_native_interpolation_preserves_measured_sites_including_clipped():
    raw = np.arange(24 * 24, dtype=np.uint16).reshape(24, 24) + 100
    raw[9, 8] = 3510
    cube = native_interpolate(raw)
    for i, ch in enumerate(CHANNELS):
        mask = np.tile(RAW_PATTERN == ch, (6, 6))
        np.testing.assert_array_equal(cube[..., i][mask], raw[mask])


def test_demosaic_support_excludes_neighbor_of_clipped_raw_and_borders():
    raw = np.full((32, 32), 1000, np.uint16)
    raw[16, 16] = 3500
    valid = support_mask(raw, 3500, 0, radius=6)
    assert not valid[16, 22] and not valid[16, 10]
    assert valid[16, 23] and valid[16, 9]
    assert not valid[5, 15]
    assert not reduce_support(valid)[4, 4]


def test_tile_average_reduces_exact_4_by_4_blocks():
    x = np.arange(8 * 12 * 4, dtype=float).reshape(8, 12, 4)
    a = tile_average(x)
    assert a.shape == (2, 3, 4)
    np.testing.assert_allclose(a[1, 2], x[4:8, 8:12].mean((0, 1)))


def test_display_white_balance_neutralizes_patch_without_mutating_linear_data():
    cube = np.ones((20, 20, 4), np.float32) * np.array([.2, .4, .1, .6], np.float32)
    before = cube.copy()
    good = np.ones(cube.shape[:2], bool)
    rgb, info = display_rgb(cube, good, good)
    np.testing.assert_array_equal(cube, before)
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])
    np.testing.assert_allclose(info["combined_display_gains"], [1.25, .625, 2.5])
    np.testing.assert_allclose(ndvi_linear(cube), .5, atol=1e-6)


def test_ndvi_undefined_does_not_become_zero():
    cube = np.array([[[.0, .2, .3, .0], [-.1, .2, .3, .4], [.2, .2, .3, .6]]], np.float32)
    n = ndvi_linear(cube)
    assert np.isnan(n[0, :2]).all()
    assert n[0, 2] == pytest.approx(.5)


def test_contrast_white_balance_remains_neutral_on_patch():
    l = np.linspace(.1, .5, 30, dtype=np.float32)[None, :].repeat(30, 0)
    cube = l[..., None] * np.array([.5, 1., 2., 1.], np.float32)
    good = np.ones(l.shape, bool)
    p = np.zeros(l.shape, bool); p[:, 10:20] = True
    rgb, info = display_rgb(cube, p, good, contrast=True)
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])
    assert rgb[0, -1, 0] > rgb[0, 0, 0]
    assert len(info["luma_p1_p99"]) == 2
