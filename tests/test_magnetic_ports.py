"""PI20 current-first magnetic ports against independent full equations."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from cln import CLNModel
from scikit_femm_mor import CurrentPortOperators


def test_complete_current_cln_matches_full_transient_and_impedance():
    K = diags([1., 2., 4., 8.]).tocsr()
    M = diags([.2, .4, .3, .7]).tocsr()
    B = np.array([[1., .2], [.3, 1.], [.2, -.5], [.7, .3]])
    model = CLNModel.from_current_operators(CurrentPortOperators(K, M, B, ('a', 'b')), 2)
    assert model.stages == 2
    # Independent PI20 (29),(30) last-R circuit identity, including mutual
    # noncommuting R/L blocks; this is stronger than a scalar diagonal case.
    from scipy.linalg import block_diag
    D = block_diag(*model.inductances)
    cumulative = np.kron(np.tril(np.ones((2, 2))), np.eye(2))
    H = cumulative.T@block_diag(*model.resistances)@cumulative
    np.testing.assert_allclose(model.reduced_mass, D@np.linalg.solve(H, D), atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(model.reduced_load, np.vstack((model.inductances[0], np.zeros((2, 2)))), atol=1e-13, rtol=1e-12)
    times = np.linspace(0., 1., 101)
    values = np.column_stack((np.sin(3*times), .2*np.sin(7*times)))
    trace = model.simulate_current(times, values)
    full = np.zeros((len(times), 4))
    for k, dt in enumerate(np.diff(times), 1):
        full[k] = spsolve(K+M/dt, B@values[k]+M@full[k-1]/dt)
    np.testing.assert_allclose(model.reconstruct_potential(trace.branch_currents), full, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(trace.flux, full@B, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(trace.power_balance_residual, 0., atol=1e-12)
    assert np.min(trace.joule_power) >= 0
    frequencies = np.array([0., .1, 1., 100.])
    reference = np.asarray([1j*2*np.pi*f*B.T@spsolve(K+1j*2*np.pi*f*M, B) for f in frequencies])
    np.testing.assert_allclose(model.impedance(frequencies), reference, atol=1e-12, rtol=1e-12)
    for matrix in model.impedance(frequencies):
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        assert np.linalg.eigvalsh(matrix.real).min() >= -1e-13


def test_one_current_stage_matches_published_ladder_equation():
    op = CurrentPortOperators(csr_matrix([[2.]]), csr_matrix([[3.]]), np.array([[4.]]), ('Hc',))
    model = CLNModel.from_current_operators(op, 1)
    L, R = model.inductances[0, 0, 0], model.resistances[0, 0, 0]
    assert L == pytest.approx(8.)
    assert R == pytest.approx(L*L/12.)
    times = np.array([0., .02, .07])
    source = np.array([[0.], [1.], [.7]])
    trace = model.simulate_current(times, source)
    x = 0.
    for k, dt in enumerate(np.diff(times), 1):
        x = (L*x/dt+R*source[k, 0])/(L/dt+R)
        assert trace.branch_currents[k, 0] == pytest.approx(x)


def test_static_and_partial_rank_modes_are_not_regularized():
    op = CurrentPortOperators(diags([2., 3.]), csr_matrix((2, 2)), np.eye(2), ('c', 's'))
    model = CLNModel.from_current_operators(op, 4)
    assert model.stages == 1 and len(model.resistances) == 0
    assert model.diagnostics['stop_reason'] == 'electric_block_exhaustion'
    trace = model.simulate_current([0., .1], [[0., 0.], [2., 3.]])
    np.testing.assert_allclose(trace.flux[-1], [1., 1.])
    np.testing.assert_allclose(trace.joule_power, 0.)
    partial = CurrentPortOperators(diags([2., 3.]), diags([1., 0.]), np.eye(2), ('c', 's'))
    assert CLNModel.from_current_operators(partial, 3).diagnostics['stop_reason'] == 'electric_block_rank_loss'
    duplicate = CurrentPortOperators(diags([2., 3.]), diags([1., 1.]), np.ones((2, 2)), ('c', 's'))
    with pytest.raises(ArithmeticError, match='Dependent'):
        CLNModel.from_current_operators(duplicate, 1)
