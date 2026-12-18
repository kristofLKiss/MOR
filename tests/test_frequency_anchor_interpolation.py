"""Check physical cross terms, complex cache reconstruction and held-out weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import team36_frequency_anchor_interpolation as experiment
import numpy as np
import pytest


def test_linear_frequency_weights_and_no_extrapolation():
    assert experiment.interpolation_weights(1000)==pytest.approx([1,0])
    assert experiment.interpolation_weights(1500)==pytest.approx([.5,.5])
    assert experiment.interpolation_weights(2000)==pytest.approx([0,1])
    with pytest.raises(ValueError):experiment.interpolation_weights(999)


def test_cross_grams_preserve_loss_of_complex_blended_field():
    rng=np.random.default_rng(42)
    U=rng.normal(size=(5,4));metric=np.diag(np.arange(1.,6.))
    c=rng.normal(size=4)+1j*rng.normal(size=4)
    H=np.array([U.T@metric@U]);frequency=1500.
    q=experiment.heat_from_coordinates(H,c,frequency)[0]
    a=U@c
    assert q==pytest.approx((2*np.pi*frequency)**2*np.vdot(a,metric@a).real)
    block=H.copy();block[:,:2,2:]=0;block[:,2:,:2]=0
    assert not np.isclose(experiment.heat_from_coordinates(block,c,frequency)[0],q)


def test_real_cache_basis_reconstructs_complex_interpolation():
    low=np.array([1+2j,3-4j]);high=np.array([5-6j,7+8j]);w=np.array([.3,.7])
    U=np.column_stack([low.real,low.imag,high.real,high.imag])
    assert U@experiment.cache_coordinates(w)==pytest.approx(w[0]*low+w[1]*high)


def test_both_local_networks_are_evaluated_at_the_query_frequency():
    from types import SimpleNamespace
    models=[SimpleNamespace(K=np.diag([k,2*k]),M=np.diag([.01,.03]),B=np.array([1.,2.]))
            for k in (1.,3.)]
    weights=np.array([.5,.5]);query=1500.;current=3500.
    c=experiment.cln_coordinates(models,query,current,weights)
    expected=np.concatenate([.5*current*m.B/(np.diag(m.K)+2j*np.pi*query*np.diag(m.M)) for m in models])
    assert c==pytest.approx(expected)
