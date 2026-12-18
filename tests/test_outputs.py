"""Independent quadratic/energy/electric-field checks for physical outputs."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from cln import CLNModel, ScalarOperators
from scikit_femm_mor import MultiportOperators, QuadraticOutput


def model(ports):
    rng = np.random.default_rng(72)
    Q = rng.normal(size=(10, 7))
    F = rng.normal(size=(10, ports))
    K = diags(np.arange(1., 8.))
    common = dict(free_dofs=np.arange(1, 8), full_dof_count=9,
                  metadata={'conductivity_rows': {'copper': (0, 4), 'core': (4, 10)}},
                  conductivity_factor=csr_matrix(Q))
    if ports == 1:
        op = ScalarOperators(K, csr_matrix(Q.T@Q), Q.T@F[:, 0], float(F[:, 0]@F[:, 0]), source_factor=F[:, 0], **common)
    else:
        op = MultiportOperators(K, csr_matrix(Q.T@Q), Q.T@F, F.T@F, ('a', 'b'), source_factor=F, **common)
    return CLNModel.from_operators(op, 2, termination='last_resistor'), Q, F


@pytest.mark.parametrize('ports', [1, 2])
def test_reconstruction_energy_and_native_quadratic(ports):
    m, Q, F = model(ports)
    shape = (2,) if ports == 1 else (2, ports)
    x = np.arange(1., 1+np.prod(shape)).reshape(shape)/10
    full = m.reconstruct_potential(x)
    assert full[0] == full[-1] == 0
    np.testing.assert_allclose(full[1:-1], m.ladder.magnetic_basis@x.ravel())
    energy = m.magnetic_energy_output()
    expected = .5*full[1:-1]@(m.operators.K@full[1:-1])
    assert energy.evaluate(x)[0] == pytest.approx(expected)
    assert energy.evaluate(x*(1+1j), convention='peak')[0] == pytest.approx(expected)
    C = np.diag(np.arange(1., 10.))
    evaluator = lambda a: np.array([a@C@a, a@a])
    output = m.reduce_quadratic_output(evaluator, names=('force', 'torque'))
    np.testing.assert_allclose(output.evaluate(x), evaluator(full), rtol=2e-13)
    batch = np.stack((x, 2*x))
    np.testing.assert_allclose(output.evaluate(batch)[1], 4*evaluator(full), rtol=2e-13)
    np.testing.assert_allclose(output.evaluate((1+2j)*x, convention='peak'), 2.5*evaluator(full), rtol=2e-13)
    np.testing.assert_allclose(output.evaluate((1+2j)*x, convention='rms'), 5*evaluator(full), rtol=2e-13)


@pytest.mark.parametrize('ports', [1, 2])
def test_material_loss_against_independent_electric_factor(ports):
    m, Q, F = model(ports)
    shape = (2,) if ports == 1 else (2, ports)
    derivative = np.arange(1., 1+np.prod(shape)).reshape(shape)/20
    voltage = .7 if ports == 1 else np.array([.7, -.3])
    loss = m.joule_loss_model()
    electric = F@np.atleast_1d(voltage)-Q@m.ladder.magnetic_basis@derivative.ravel()
    expected = [electric[:4]@electric[:4], electric[4:]@electric[4:]]
    np.testing.assert_allclose(loss.evaluate(derivative, voltage), expected, rtol=2e-13)
    np.testing.assert_allclose(loss.evaluate((1+1j)*derivative, (1+1j)*voltage, convention='peak'), expected, rtol=2e-13)
    times = np.array([0., .01, .03, .06])
    source = (lambda t: .7*np.cos(t)) if ports == 1 else (lambda t: np.array([.7*np.cos(t), -.3*np.sin(t)]))
    trace = m.simulate_voltage(times, source)
    report = loss.evaluate_trace(trace)
    a = m.reconstruct_potential(trace.branch_currents, full=False)
    da = np.diff(a, axis=0)/np.diff(times)[:, None]
    v = np.asarray(trace.voltage)[1:].reshape(-1, ports)
    E = v@F.T-(Q@da.T).T
    np.testing.assert_allclose(report.total, np.sum(E**2, axis=1), rtol=1e-12)
    np.testing.assert_allclose(report.total, trace.joule_power[1:], rtol=1e-10, atol=1e-12)


def test_output_contracts():
    m, _, _ = model(1)
    with pytest.raises(ValueError, match='homogeneous'):
        m.reduce_quadratic_output(lambda a: np.array([1+a@a]), names=('bad',))
    with pytest.raises(ValueError, match='consistency'):
        m.reduce_quadratic_output(lambda a: np.array([(a@a)**2]), names=('bad',))
    with pytest.raises(ValueError, match='trailing'):
        m.reconstruct_potential(np.ones(3))
    with pytest.raises(ValueError, match='real'):
        m.magnetic_energy_output().evaluate(np.ones(2)*1j)
    with pytest.raises(ValueError, match='symmetric'):
        QuadraticOutput(np.array([[[1., 1.], [0., 1.]]]), (2,), ('bad',))
    m = CLNModel.from_operators(m.operators, 2, retain_basis=False)
    with pytest.raises(ValueError, match='retain_basis'):
        m.reconstruct_potential(np.ones(2))


def test_last_inductor_physical_loss_keeps_tail_correction():
    m, _, _ = model(2)
    times = np.linspace(0., .1, 11)
    source = lambda t: np.array([.7*np.cos(t), -.3*np.sin(t)])
    estimate = m.estimate_transient_error(times, source, stages=2)
    shorter = m.truncate(2)
    physical = shorter.joule_loss_model().evaluate_trace(estimate.trace)
    np.testing.assert_allclose(physical.total-estimate.trace.joule_power[1:],
        estimate.instantaneous_indicator_squared, rtol=2e-10, atol=1e-12)


def test_operator_only_loss_fallback():
    original, _, _ = model(1)
    op = original.operators
    plain = ScalarOperators(op.K, op.M, op.q, op.g)
    aggregate = CLNModel.from_operators(plain, 2, termination='last_resistor')
    xdot = np.array([.2, -.1])
    value = aggregate.joule_loss_model().evaluate(xdot, .5)
    reference = original.joule_loss_model().evaluate(xdot, .5).sum()
    assert value.shape == (1,)
    assert value[0] == pytest.approx(reference, rel=1e-10)
