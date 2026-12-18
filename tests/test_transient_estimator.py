"""Discrete 2024 estimator identity, including BE and passive circuit terms."""
import numpy as np
import pytest
from scipy.sparse import diags, csr_matrix
from cln import CLNModel, ScalarOperators, MultiportOperators


@pytest.mark.parametrize('ports', [1, 2])
@pytest.mark.parametrize('source_r', [0., .2])
def test_accumulated_field_bound_and_discrete_identity(ports, source_r):
    rng = np.random.default_rng(804)
    K, M = np.diag(np.arange(2., 8.)), np.diag(np.arange(1., 7.))
    B = rng.normal(size=(6, ports))
    G = B.T@np.linalg.solve(M, B)+2*np.eye(ports)
    op = (ScalarOperators(csr_matrix(K), csr_matrix(M), B[:, 0], G[0, 0]) if ports == 1
          else MultiportOperators(csr_matrix(K), csr_matrix(M), B, G, ('first', 'second')))
    model = CLNModel.from_operators(op, 3)
    times = np.array([0., .01, .025, .05, .09, .15])
    voltage = np.sin(21*times[:, None]+np.arange(ports))
    estimate = model.estimate_transient_error(times, voltage[:, 0] if ports == 1 else voltage,
                                              stages=1, source_resistance=source_r)
    states = estimate.trace.branch_currents.reshape(len(times), ports)
    basis = model.ladder.magnetic_basis[:, :ports]
    L = model.ladder.inductances[0] if ports > 1 else np.array([[model.ladder.inductances[0]]])
    electric_next = np.vstack([np.eye(ports), -np.linalg.solve(L.T, basis.T).T])
    augmented = np.block([[G, B.T], [B, M]])
    dt = np.diff(times)
    source = source_r*np.eye(ports)
    P = np.linalg.inv(np.eye(ports)+source@G)
    effective_mass = M-B@P@source@B.T
    full = [np.zeros(6)]; true, complement, magnetic, increment, source_error = [], [], [], [], []
    old_delta = np.zeros(6)
    port_v = estimate.trace.voltage.reshape(len(times), ports)
    port_i = estimate.trace.current.reshape(len(times), ports)
    for k, step in enumerate(dt, 1):
        updated = np.linalg.solve(K+effective_mass/step, B@P@voltage[k]+effective_mass@full[-1]/step)
        derivative = (updated-full[-1])/step
        full_v = P@(voltage[k]+source@B.T@derivative)
        full_i = G@full_v-B.T@derivative
        reduced = basis@states[k]
        reduced_dot = basis@((states[k]-states[k-1])/step)
        exact_e = np.r_[full_v, -derivative]
        plus = np.r_[port_v[k], -reduced_dot]
        tail_v = np.atleast_1d(estimate.tail_voltage[k-1])
        electric = plus-electric_next@tail_v
        quadratic = lambda x: x@augmented@x
        true.append(quadratic(electric-exact_e))
        complement.append(quadratic(plus-exact_e))
        delta = reduced-updated
        magnetic.append(delta@K@delta)
        increment.append((delta-old_delta)@K@(delta-old_delta))
        source_error.append(2*(port_i[k]-full_i)@source@(port_i[k]-full_i))
        old_delta = delta
        full.append(updated)
    accumulated_main = np.cumsum(dt*(np.asarray(true)+complement))
    expected = accumulated_main+magnetic+np.cumsum(increment)+np.cumsum(dt*source_error)
    np.testing.assert_allclose(estimate.integrated_squared_bound, expected, rtol=4e-11, atol=2e-14)
    assert np.all(estimate.integrated_squared_bound >= np.cumsum(dt*true)-2e-14)
    np.testing.assert_allclose(estimate.time_average_squared_bound,
                               estimate.integrated_squared_bound/times[1:])


def test_transient_estimator_needs_next_resistance():
    op = ScalarOperators(diags([2., 3.]), diags([1., 2.]), [.4, .6], 4.)
    model = CLNModel.from_operators(op, 1)
    with pytest.raises(ValueError, match='next resistance'):
        model.estimate_transient_error([0., .1], [0., 1.], stages=1)
