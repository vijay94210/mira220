import numpy as np

from experiments.narrowband_reconstruction.tile_run import (
    CHANNELS, RAW_PATTERN, fit_model, metrics, tiles, warp,
)


def test_stored_raw_cfa_and_tile_means():
    tile = np.zeros((4, 4), dtype=np.uint16)
    for i, ch in enumerate(CHANNELS):
        tile[RAW_PATTERN == ch] = 100 * (i + 1)
    raw = np.tile(tile, (3, 2))
    cube, valid, _ = tiles(raw, 3500, 10)
    assert cube.shape == (3, 2, 4)
    np.testing.assert_allclose(cube[2, 1], [90, 190, 290, 390])
    assert valid.all()


def test_clipped_single_photosite_invalidates_its_tile_channel():
    raw = np.full((8, 8), 500, np.uint16)
    y, x = np.argwhere(RAW_PATTERN == "G")[0]
    raw[y, x] = 3500
    cube, valid, _ = tiles(raw, 3500, 0)
    assert not valid[0, 0, 1]
    assert valid[0, 0, [0, 2, 3]].all()
    assert valid[1, 1].all()


def test_warp_does_not_blend_invalid_samples_into_valid_output():
    cube = np.ones((6, 6, 4), np.float32)
    valid = np.ones_like(cube, bool)
    valid[2, 2, 0] = False
    transform = np.array([[1, 0, .5], [0, 1, .5], [0, 0, 1]], float)
    result, mask = warp(cube, valid, transform, (6, 6))
    assert not mask[2:4, 2:4, 0].any()
    np.testing.assert_allclose(result[mask], 1)


def test_linear_model_recovers_known_mixing():
    rng = np.random.default_rng(123)
    x = rng.uniform(.1, .4, (200, 4))
    a = np.eye(4)*.8 + .02
    b = np.array([.03, .02, .01, .05])
    y = x @ a + b
    fitted_a, fitted_b = fit_model(x[:150], y[:150], "full", 0)
    np.testing.assert_allclose(fitted_a, a, atol=1e-10)
    np.testing.assert_allclose(fitted_b, b, atol=1e-10)
    assert metrics(y[150:], x[150:] @ fitted_a + fitted_b)["ndvi_rmse"] < 1e-10
