import numpy as np
import pytest
from scikit_femm_mor.front_reuse import front_positions,front_distance


def test_linear_front_and_penetration_endpoints():
    r=np.linspace(0,.03,601)
    t=np.array([1043.15+1e4*(r-.0123),r*0+300,r*0+1200])
    assert front_positions(r,t)==pytest.approx([.0123,.03,0])


def test_opposite_motion_cannot_cancel_and_anchor_motion_accumulates():
    z=np.array([0.,.5]);anchor=np.array([.02,.02])
    d=front_distance(anchor+[-.0003,.0003],anchor,z)
    assert d['front_mean_m']==pytest.approx(.0003)
    assert d['front_max_m']==pytest.approx(.0003)
    assert front_distance(anchor-.0002,anchor,z)['front_mean_m']==pytest.approx(.0002)


def test_hot_island_is_explicitly_uncovered():
    assert np.isnan(front_positions([0,1,2],[[300,1200,300]])[0])
    assert not front_distance([np.nan],[0],[0,1])['front_valid']




    # No electromagnetic loss/source error participates in this gate.


def sampled_gate(mean=.00025,maximum=.0008):
    from scipy.sparse import eye
    from scikit_femm_mor.front_reuse import SampledFrontCoverage
    r=np.linspace(0,.03,601);z=np.linspace(0,.5,21)
    t=np.tile(1043.15+1e4*(r-.02),len(z))
    selector=eye(len(t),format='csr')[np.linspace(0,len(t)-1,256,dtype=int)]
    policy=SampledFrontCoverage(selector,np.ones(256),eye(len(t),format='csr'),r,z,
        mean_m=mean,maximum_m=maximum)
    return policy,t


def test_sampled_policy_new_mean_and_max_limits_are_independent():
    gate,t=sampled_gate();gate.add(t)
    assert gate.query(t+2.4)[0]==0
    assert gate.query(t+2.6)[1]['reason']=='front_mean'
    shifted=t.copy().reshape(21,601);shifted[10]+=8.1
    assert gate.query(shifted.ravel())[1]['reason']=='front_max'
    strict,_=sampled_gate(mean=.0002,maximum=.0006);strict.add(t)
    assert strict.query(t+2.4)[1]['reason']=='front_mean'


def test_sampled_forecast_anchor_is_separate_and_has_no_representation_gate():
    gate,t=sampled_gate()
    assert gate.query(t)[1]['reason']=='empty_library'
    proposal=[gate.describe(t)]
    assert gate.query(t+2.4,proposal)[0]==0
    assert not gate.anchors
    gate.add(t);t[:]+=100
    assert gate.query(t)[1]['reason']=='thermal_support'
    with pytest.raises(ValueError):gate.query(t*np.nan)


def test_equidistant_control_volume_weights_and_boundary_samples():
    from scikit_femm_mor.front_reuse import equidistant_temperature_samples
    points,w=equidistant_temperature_samples(.03,.5)
    assert points.shape==(2,256)
    assert np.all(w>0) and w.sum()==pytest.approx(1)
    assert points[0].min()==0 and points[0].max()==.03
    assert points[1].min()==0 and points[1].max()==.5
    assert np.unique(points[0]).size==np.unique(points[1]).size==16
