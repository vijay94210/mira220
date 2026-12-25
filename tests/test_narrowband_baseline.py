import numpy as np
import pytest
pytest.importorskip('scipy')
from experiments.narrowband_reconstruction.apply_baseline import read_baseline,reconstruct
from experiments.narrowband_reconstruction.tile_run import RAW_PATTERN,CHANNELS
from mira220 import DEFAULT_MODEL_PATH
from mira220.cli import build_parser


def test_frozen_baseline_matrix_and_preprocessing():
    m=read_baseline()
    assert m['name']=='multispectral_hybrid_v1'
    assert m['input_preprocessing']['input_scale_dn']==3500
    values={'R':900,'G':1700,'B':500,'IR':1200}
    raw=np.tile(np.vectorize(values.get)(RAW_PATTERN),(8,8)).astype(np.uint16)
    cube,mask=reconstruct(raw,m)
    expected=np.array([values[c] for c in CHANNELS])/3500 @ np.array(m['A'])+np.array(m['b'])
    np.testing.assert_allclose(cube[mask],np.broadcast_to(expected,cube[mask].shape),atol=1e-6)
    assert np.isnan(cube[~mask]).all()
    np.testing.assert_allclose(cube[...,3][mask],1200/3500*.8374480204983861,atol=1e-6)


def test_multispectral_is_opt_in_not_previous_default():
    parser=build_parser()
    assert parser.parse_args(['process']).model==DEFAULT_MODEL_PATH
    assert parser.parse_args(['process-multispectral','input.raw']).model.name=='multispectral_hybrid_v1.yaml'
