"""Published circuit KCL versus the production CLN-field descriptor."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import numpy as np
import pytest
from scipy.sparse import csr_matrix,diags
from scikit_femm_mor.magnetic_ports import CurrentPortOperators
from scikit_femm_mor.shifted_cln import build_shifted_cln
from reference_shifted_circuit import build_published_circuit


def fixture():
    rng=np.random.default_rng(116)
    q,_=np.linalg.qr(rng.normal(size=(18,18)))
    # Noncommuting SPD K and PSD M (including insulating/null directions).
    K=csr_matrix(q@np.diag(np.geomspace(1,15,18))@q.T)
    M=diags(np.r_[0.,0.,np.geomspace(1e-5,1,16)])
    b=rng.normal(size=(18,1))
    return CurrentPortOperators(K,M,b,('current',))


@pytest.mark.parametrize('shift,first,stages',[(0,2,5),(30,1,5),(300,2,7),(3000,3,7)])
def test_stamped_published_circuit_matches_descriptor_and_physical_forms(shift,first,stages):
    op=fixture();c=build_published_circuit(op,stages,shift_hz=shift,first_stages=first)
    rom=build_shifted_cln(op,stages,shift_hz=shift,first_stages=first)
    F,G=c.stamp();W=c.flux_field_map
    def scaled_error(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)
    assert scaled_error(F,W.T@(op.K@W))<2e-8
    assert scaled_error(G,W.T@(op.M@W))<2e-8
    np.testing.assert_allclose(W.T@op.B[:,0],np.eye(stages)[:,0],atol=2e-8)
    for f in np.geomspace(.1,2e4,19):
        z,p,a=rom.response(f,current=3.)
        zz,pp,aa,_=c.response(f,current=3.)
        np.testing.assert_allclose(zz,z,rtol=2e-8,atol=1e-10)
        np.testing.assert_allclose(pp,p,rtol=2e-8,atol=1e-10)
        assert np.linalg.norm(aa-a)/np.linalg.norm(a)<2e-8
        np.testing.assert_allclose(pp,9*zz.real,rtol=2e-8)


def test_time_domain_voltage_field_and_dissipation_equivalence():
    op=fixture();c=build_published_circuit(op,6,shift_hz=300,first_stages=2)
    rom=build_shifted_cln(op,6,shift_hz=300,first_stages=2)
    times=np.linspace(0,.01,101);current=np.sin(2*np.pi*300*times)
    ref=c.simulate(times,current);x=np.zeros((len(times),6))
    for k,dt in enumerate(np.diff(times),1):
        x[k]=np.linalg.solve(rom.K+rom.M/dt,rom.B*current[k]+rom.M@x[k-1]/dt)
    fields=x@rom.basis.T;v=np.diff(x@rom.B)/np.diff(times)
    dx=np.diff(x,axis=0)/np.diff(times)[:,None];power=np.sum(dx*(dx@rom.M),axis=1)
    np.testing.assert_allclose(ref['field'],fields,rtol=2e-8,atol=1e-10)
    np.testing.assert_allclose(ref['voltage'],v,rtol=2e-8,atol=1e-9)
    np.testing.assert_allclose(ref['power'],power,rtol=2e-8,atol=1e-9)


def test_wrong_tail_or_missing_auxiliary_elements_is_detectable():
    op=fixture();c=build_published_circuit(op,4,shift_hz=300,first_stages=2)
    rom=build_shifted_cln(op,4,shift_hz=300,first_stages=2)
    f=2000.;z=rom.response(f)[0]
    assert abs(c.response(f,termination='last_inductor')[0]/z-1)>1e-3
    assert abs(c.response(f,include_auxiliary=False)[0]/z-1)>1e-3
