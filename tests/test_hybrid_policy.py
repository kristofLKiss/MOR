import numpy as np
import pytest
from scikit_femm_mor.hybrid_policy import ReuseEconomics,forecast_reuses,MeshAwareCosts


def test_current_fom_is_sunk_and_one_fast_reuse_does_not_pay():
    gate=ReuseEconomics(6.,.001)
    assert not gate.promote(0,100.)['build']
    assert not gate.promote(1,2.)['build']
    assert gate.promote(1,15.)['build']


def test_repeated_reuse_can_amortize_and_slow_rom_cannot():
    assert ReuseEconomics(6.,.001).promote(5,2.)['build']
    assert not ReuseEconomics(1.,3.).promote(100,2.)['build']
    with pytest.raises(ValueError):ReuseEconomics(-1.,0.)


def test_forecast_uses_every_recent_rate_and_remaining_schedule():
    t=np.array([300.,500.])
    coverage=lambda value: np.max(abs(value-t))<=5.
    assert forecast_reuses(t,[],[1,1],coverage)==0
    history=[(1.,np.array([1.,0.])),(1.,np.array([2.,0.]))]
    assert forecast_reuses(t,history,[1,1,1,1],coverage)==2
    assert forecast_reuses(t,history,[1],coverage)==1
    assert forecast_reuses(t,history,[],coverage)==0


def test_curie_local_change_is_not_hidden_by_averaging():
    t=np.array([1043.15,300.,300.])
    assert forecast_reuses(t,[(.5,np.array([2.,0.,0.]))],[.5,.5],
        lambda value: abs(value[0]-t[0])<=.5)==0


def measured_costs():
    costs=MeshAwareCosts()
    for name,value in [('build',3.3),('network',.001),('recovery',.003),('interpolation',1.03)]:
        costs.observe(name,value,40000)
    return costs


def test_stable_mesh_does_not_inherit_interpolation_cost():
    costs=measured_costs()
    stable=costs.estimate(40000,8,[False]*8)
    moving=costs.estimate(40000,8,[True]*8)
    assert stable['online_seconds']==pytest.approx(.004)
    assert moving['online_seconds']==pytest.approx(1.034)
    assert ReuseEconomics(stable['build_seconds'],stable['online_seconds']).promote(8,1.45)['build']
    assert not ReuseEconomics(moving['build_seconds'],moving['online_seconds']).promote(8,1.45)['build']


def test_remesh_cost_persists_after_first_mesh_change():
    estimate=measured_costs().estimate(40000,2,[False,True])
    assert estimate['expected_cross_mesh_fraction']==pytest.approx((.5+.75)/2)


def test_component_scaling_and_checkpoint_roundtrip():
    costs=measured_costs()
    restored=MeshAwareCosts(costs.samples)
    small=restored.estimate(20000,8,[False]*8)
    assert small['build_seconds']==pytest.approx(1.65)
    assert small['components_s']['network']==pytest.approx(.001)
    assert small['components_s']['recovery']==pytest.approx(.0015)
    assert costs.estimate(40000,8,[])==restored.estimate(40000,8,[])


def test_missing_or_invalid_cost_evidence_is_not_silently_zero():
    with pytest.raises(ValueError):MeshAwareCosts().estimate(10,1,[])
    with pytest.raises(ValueError):measured_costs().observe('recovery',float('nan'),10)
    with pytest.raises(ValueError):measured_costs().estimate(10,-1,[])
