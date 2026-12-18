"""Transparent block-CLN/FE references, not a substitute for paper geometry."""
import numpy as np
import pytest
from scipy.sparse import diags, csr_matrix
from cln import CLNModel, ScalarOperators, MultiportOperators


def operators():
    K = np.diag([2., 3., 5., 7., 11., 13.])
    K += .08*np.ones((6, 6))
    M = np.diag([1., 2., 3., 1.5, 2.5, 4.])
    B = np.array([[1., .2], [.3, .9], [.5, -.4], [.1, .7], [.6, .3], [-.2, .4]])
    G = B.T@np.linalg.solve(M, B)+np.array([[1., .2], [.2, 1.4]])
    return MultiportOperators(csr_matrix(K), csr_matrix(M), B, G, ('first', 'second'))


@pytest.mark.parametrize('initialization', ['voltage', 'current'])
def test_full_matrix_transfer_and_reciprocity(initialization):
    op = operators()
    model = CLNModel.from_operators(op, 3, initialization=initialization, termination='last_resistor')
    f = np.array([0., .1, 1., 10.])
    y = model.admittance(f)
    for k, frequency in enumerate(f):
        s = 2j*np.pi*frequency
        exact = op.G-s*op.B.T@np.linalg.solve((op.K+s*op.M).toarray(), op.B)
        np.testing.assert_allclose(y[k], exact, rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(y[k], y[k].T, rtol=1e-13, atol=1e-13)
        assert np.linalg.eigvalsh((y[k]+y[k].conj().T)/2)[0] > 0


def test_one_port_matrix_limit_matches_scalar():
    scalar = ScalarOperators(diags([2., 5., 9.]), diags([3., 2., 4.]), [.8, .6, .3], 4.)
    block = MultiportOperators(scalar.K, scalar.M, scalar.q[:, None], [[scalar.g]], ('one',))
    a = CLNModel.from_operators(scalar, 2, termination='last_resistor')
    b = CLNModel.from_operators(block, 2, termination='last_resistor')
    np.testing.assert_allclose(a.ladder.resistances, b.ladder.resistances[:, 0, 0], rtol=1e-12)
    np.testing.assert_allclose(a.ladder.inductances, b.ladder.inductances[:, 0, 0], rtol=1e-12)
    times = np.linspace(0., .2, 21)
    trace_a = a.simulate_voltage(times, lambda t: np.sin(4*t))
    trace_b = b.simulate_voltage(times, lambda t: [np.sin(4*t)])
    np.testing.assert_allclose(trace_a.current, trace_b.current[:, 0], rtol=2e-13)


def test_port_permutation_orientation_and_estimator_scope():
    op = operators()
    P = np.array([[0., -1.], [1., 0.]])
    changed = MultiportOperators(op.K, op.M, op.B@P, P.T@op.G@P, ('second', 'reversed_first'))
    a = CLNModel.from_operators(op, 2, termination='last_resistor')
    b = CLNModel.from_operators(changed, 2, termination='last_resistor')
    for f in [0., 1., 30.]:
        np.testing.assert_allclose(b.admittance(f), P.T@a.admittance(f)@P, rtol=2e-12, atol=1e-13)
    with pytest.raises(TypeError, match='scalar field CLN'):
        b.estimate_harmonic_error([1.], stages=1)


def test_transient_matches_discrete_fem_and_power():
    op = operators()
    model = CLNModel.from_operators(op, 3, termination='last_resistor')
    times = np.linspace(0., .3, 31)
    v = np.column_stack([np.sin(8*times), .4*(times > .1)])
    a = np.zeros(len(op.B)); reference = [np.zeros(2)]
    for k, dt in enumerate(np.diff(times), 1):
        next_a = np.linalg.solve((op.K+op.M/dt).toarray(), op.B@v[k]+op.M@a/dt)
        reference.append(op.current(v[k], (next_a-a)/dt))
        a = next_a
    trace = model.simulate_voltage(times, v)
    np.testing.assert_allclose(trace.current, reference, rtol=3e-11, atol=2e-12)
    assert trace.branch_currents.shape == (len(times), 3, 2)
    assert np.max(abs(trace.power_balance_residual)) < 2e-13
    assert np.min(trace.joule_power) >= -1e-14
    source = np.array([[.02, .003], [.003, .01]])
    trace_source = model.simulate_voltage(times, v, source_resistance=source)
    assert np.max(abs(trace_source.power_balance_residual)) < 2e-13
    assert np.min(trace_source.source_resistor_power) >= 0


def test_dependent_initial_magnetic_ports_are_explicit():
    op = MultiportOperators(diags([1., 2.]), diags([1., 2.]), [[1., 2.], [.5, 1.]], 100*np.eye(2), ('a', 'b'))
    with pytest.raises(ArithmeticError, match='rank deficient'):
        CLNModel.from_operators(op, 2)


def test_three_phase_general_port_dimension():
    rng = np.random.default_rng(718)
    Q = rng.normal(size=(16, 9))
    seed = rng.normal(size=(16, 3))
    op = MultiportOperators(diags(np.arange(2., 11.)), csr_matrix(Q.T@Q), Q.T@seed,
                            seed.T@seed, ('u', 'v', 'w'),
                            conductivity_factor=csr_matrix(Q), source_factor=seed)
    model = CLNModel.from_operators(op, 3, termination='last_resistor')
    times = np.linspace(0., .1, 21)
    voltage = np.sin(2*np.pi*10*times[:, None]-2*np.pi*np.arange(3)/3)
    trace = model.simulate_voltage(times, voltage)
    state = np.zeros(9)
    for k, dt in enumerate(np.diff(times), 1):
        updated = np.linalg.solve((op.K+op.M/dt).toarray(), op.B@voltage[k]+op.M@state/dt)
        np.testing.assert_allclose(trace.current[k], op.current(voltage[k], (updated-state)/dt), rtol=3e-10, atol=1e-10)
        state = updated


def test_partial_block_rank_loss_stops_without_regularization():
    op = MultiportOperators(diags([1., 2., 4.]), diags([1., 2., 3.]),
                            [[1., 0.], [0., 1.], [1., 1.]], 10*np.eye(2), ('a', 'b'))
    model = CLNModel.from_operators(op, 3)
    assert model.ladder.stages == 1
    assert model.ladder.termination == 'last_resistor'
    assert model.ladder.diagnostics['stop_reason'] == 'magnetic_block_rank_loss'
