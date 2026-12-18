"""Analytical field-to-ladder and circuit contracts, independent of benchmarks."""
import numpy as np
import pytest
from scipy.sparse import diags, csr_matrix
from scikit_femm_mor import ScalarOperators, ScalarLadder, build_scalar_cln, simulate_voltage, admittance, uniform_conductor_resistance


@pytest.fixture
def one_mode():
    # Exact Y(s)=4-4s/(2+3s); nonzero high-frequency feedthrough.
    return ScalarOperators(diags([2.]), diags([3.]), np.array([2.]), 4.)


@pytest.mark.parametrize('initialization', ['voltage', 'current'])
def test_one_mode_matches_exact_resistor_inductor_resistor(initialization, one_mode):
    ladder = build_scalar_cln(one_mode, 1, initialization=initialization, termination='last_resistor')
    np.testing.assert_allclose(ladder.resistances, [.25, .125], atol=1e-14)
    np.testing.assert_allclose(ladder.inductances, [.125], atol=1e-14)
    f = np.array([0., .1, 1., 1000.]); s = 2j*np.pi*f
    np.testing.assert_allclose(admittance(ladder, f), 4-4*s/(2+3*s), rtol=1e-13)


def test_finite_exhaustion_preserves_the_resistive_tail(one_mode):
    ladder = build_scalar_cln(one_mode, 8)
    assert ladder.stages == 1
    assert ladder.termination == 'last_resistor'
    assert ladder.diagnostics['exhausted']
    np.testing.assert_allclose(admittance(ladder, [0., 1.]), admittance(build_scalar_cln(one_mode, 1, termination='last_resistor'), [0., 1.]))


def test_zero_eddy_diffusion_limit_terminates_as_exact_rl():
    operators = ScalarOperators(diags([2.]), diags([1.]), np.array([2.]), 4.)
    ladder = build_scalar_cln(operators, 5)
    assert ladder.stages == 1 and ladder.termination == 'last_inductor'
    np.testing.assert_allclose(admittance(ladder, [0., 1.]), 1/(.25+2j*np.pi*np.array([0., 1.])*.125))


@pytest.mark.parametrize('termination', ['last_inductor', 'last_resistor'])
def test_branch_be_energy_power_and_external_source_resistance(termination, one_mode):
    ladder = build_scalar_cln(one_mode, 1, termination=termination)
    times = np.linspace(0, 1., 51)
    trace = simulate_voltage(ladder, times, lambda t: .3 if t > 0 else 0., source_resistance=.2)
    assert np.max(abs(trace.power_balance_residual)) < 1e-14
    assert np.all(trace.joule_power >= -1e-14)
    assert np.all(trace.magnetic_energy >= 0)
    np.testing.assert_allclose(trace.voltage, trace.source_voltage-.2*trace.current)
    assert np.max(admittance(ladder, np.logspace(-3, 6, 31)).real) > 0
    assert np.min(admittance(ladder, np.logspace(-3, 6, 31)).real) >= -1e-13


def test_backward_euler_matches_closed_form_single_rl():
    ladder = ScalarLadder(np.array([2.]), np.array([3.]))
    times = np.arange(11)*.1
    trace = simulate_voltage(ladder, times, np.r_[0., np.ones(10)*4.])
    exact_be = 2*(1-(3/(3+.1*2))**np.arange(11))
    np.testing.assert_allclose(trace.current, exact_be, rtol=1e-13, atol=1e-14)


def test_sparse_owned_operators_and_invalid_physical_data():
    K = diags([2.]).tocsr(); M = diags([3.]).tocsr(); q = np.array([2.])
    op = ScalarOperators(K, M, q, 4.)
    K.data[:] = 5.; q[:] = 7.
    assert op.K[0, 0] == 2 and op.q[0] == 2
    with pytest.raises(ValueError):
        ScalarOperators(csr_matrix([[1.]]), csr_matrix([[1.]]), [1.], 0.)
    with pytest.raises(ArithmeticError):
        build_scalar_cln(ScalarOperators(diags([1.]), diags([0.]), [1.], 1.), 2)
    assert uniform_conductor_resistance(length=1., area=16e-6, conductivity=4e7) == pytest.approx(.0015625)
    with pytest.raises(ValueError):
        ScalarLadder(np.array([1.+1j]), np.array([1.]))


def test_invalid_orders_and_time_samples(one_mode):
    for stages in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            build_scalar_cln(one_mode, stages)
    ladder = build_scalar_cln(one_mode, 1)
    for times in ([0, 0], [1, 0], [0, np.nan]):
        with pytest.raises(ValueError):
            simulate_voltage(ladder, times, [0, 1])
