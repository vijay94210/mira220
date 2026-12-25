import numpy as np

from experiments.narrowband_reconstruction.saturation_run import (
    choose_methods, local_mean, recovery_candidate, simulation,
)
from experiments.narrowband_reconstruction.tile_run import CHANNELS, RAW_PATTERN, tiles


def make_raw(cube):
    h, w, _ = cube.shape
    phases = np.zeros((h, w, 4, 4), dtype=np.uint16)
    for i, ch in enumerate(CHANNELS):
        phases[..., RAW_PATTERN == ch] = cube[..., i, None]
    return phases.transpose(0, 2, 1, 3).reshape(h * 4, w * 4)


def test_local_mean_ignores_hidden_values():
    a = np.full((20, 20), 100., np.float32)
    mask = np.ones(a.shape, bool)
    mask[7:13, 7:13] = False
    a[~mask] = 100000.
    estimate, support = local_mean(a, mask, 4)
    assert support[10, 10] > .025
    np.testing.assert_allclose(estimate, 100., rtol=1e-5)


def test_local_ratio_recovers_censored_tile_but_preserves_measured_bands():
    cube = np.ones((25, 25, 4), np.uint16) * 1000
    cube[..., 1] = 2000
    cube[10:15, 10:15, 0] = 1700
    cube[10:15, 10:15, 1] = 3400
    cube[10:15, 10:15, 2:] = 1700
    raw = make_raw(cube)
    observed = np.minimum(raw, 3000)
    before, valid, _ = tiles(observed, 3000, 0)
    estimate, codes = recovery_candidate(observed, 3000, 0, "ratio_4")
    np.testing.assert_array_equal(estimate[valid], before[valid])
    assert np.all(estimate >= before)
    assert estimate[12, 12, 1] > 3300
    assert codes[12, 12, 1] == 3
    assert np.all(codes[valid] == 1)


def test_no_supported_predictor_keeps_observed_lower_bound():
    raw = np.full((80, 80), 3500, np.uint16)
    estimate, codes = recovery_candidate(raw, 3500, 0, "ratio_4")
    np.testing.assert_array_equal(estimate, 3500)
    np.testing.assert_array_equal(codes, 2)


def test_simulation_excludes_originally_censored_targets():
    cube = np.full((20, 20, 4), 1000, np.uint16)
    cube[4:6, 4:6, 1] = 3200
    cube[10:12, 10:12, 1] = 3500
    result = simulation(make_raw(cube), 3500, 0, [3000])["3000"]["G"]
    assert result["n"] == 4
    assert result["clipped"]["rmse_dn"] == 200


def test_method_selection_rejects_failed_check():
    scores = {}
    for threshold in (2800, 3000, 3200, 3400):
        row = {"n": 200, "clipped": {"rmse_dn": 100}, "neighbors_4": {"rmse_dn": 100},
               "ratio_4": {"rmse_dn": 90}, "ratio_12": {"rmse_dn": 80 if threshold != 3400 else 120}}
        scores[str(threshold)] = {ch: row for ch in CHANNELS}
    assert set(choose_methods(scores).values()) == {"clipped"}
