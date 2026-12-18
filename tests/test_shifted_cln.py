"""Independent physical/reference checks for experimental PX19 fields."""
import numpy as np
from scipy.sparse import diags
from scipy.linalg import subspace_angles
from scikit_femm_mor.magnetic_ports import CurrentPortOperators, build_current_cln
from scikit_femm_mor.shifted_cln import build_shifted_cln


def operators(n=16):
    return CurrentPortOperators(diags(np.geomspace(1., 10., n)),
        diags(np.geomspace(1e-6, 1., n)), np.ones((n, 1)), ('winding',))


def test_zero_shift_matches_ordinary_cln_transfer():
    op = operators()
    old = build_current_cln(op, 5)
    new = build_shifted_cln(op, 5, shift_hz=0., first_stages=2)
    for f in [1., 100., 10000.]:
        np.testing.assert_allclose(new.response(f)[0], old.impedance([f])[0,0,0], rtol=1e-10)


def test_switch_span_matches_independent_resolvent_space():
    op = operators()
    model = build_shifted_cln(op, 7, shift_hz=300., first_stages=2)
    # Independent rational resolvent-space construction: no Cauer coefficients.
    k, m, b = op.K.diagonal(), op.M.diagonal(), op.B[:, 0]
    columns = [b/k, m*b/k**2]
    for _ in range(5):
        columns.append(m*columns[-1]/(k+2*np.pi*300*m))
    # Scale before QR to avoid unit-dependent numerical rank decisions.
    V = np.column_stack(columns)
    V /= np.linalg.norm(V, axis=0)
    assert np.max(subspace_angles(V, model.basis)) < 2e-6
    for f in [1., 300., 2000.]:
        z, power, a = model.response(f, 2.)
        assert power > 0 and z.real > 0
        np.testing.assert_allclose(power, 4*z.real, rtol=1e-11)


def test_full_generated_space_matches_exact_diagonal_system():
    op = operators(8)
    model = build_shifted_cln(op, 8, shift_hz=100., first_stages=2)
    assert model.basis.shape[1] == 8
    for f in [.1, 10., 1000.]:
        s = 2j*np.pi*f
        exact = op.B[:,0]/(op.K.diagonal()+s*op.M.diagonal())
        z, _, a = model.response(f)
        np.testing.assert_allclose(a, exact, rtol=2e-9, atol=1e-11)
        np.testing.assert_allclose(z, s*sum(exact), rtol=1e-10)
