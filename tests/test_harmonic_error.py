"""Small deterministic checks of the 2022 field-norm estimator."""
import numpy as np
import pytest
from scipy.sparse import diags
from cln import CLNModel, ScalarOperators


@pytest.mark.parametrize('termination', ['last_resistor', 'last_inductor'])
def test_discrete_error_identity(termination):
    op = ScalarOperators(diags([2., 5., 9.]), diags([3., 2., 4.]), [.8, .6, .3], 4.)
    model = CLNModel.from_operators(op, 3)
    estimate = model.estimate_harmonic_error([.1, 1., 10.], stages=1, termination=termination, voltage=1.+.4j)
    a = model.ladder.magnetic_basis
    for k, f in enumerate(estimate.frequencies):
        s = 2j*np.pi*f
        exact = np.linalg.solve((op.K+s*op.M).toarray(), op.q*(1.+.4j))
        if termination == 'last_resistor':
            reduced = a[:, :1]@estimate.branch_currents[k]
            complement = reduced+a[:, 1]*estimate.correction_amplitude[k]
            true_sq = np.vdot(exact-reduced, op.K@(exact-reduced)).real
            comp_sq = np.vdot(complement-exact, op.K@(complement-exact)).real
            norm_sq = np.vdot(exact, op.K@exact).real
        else:
            # Cholesky-weighted augmented electric form, not a guessed nodal seed.
            augmented = np.block([[np.array([[op.g]]), op.q[None, :]], [op.q[:, None], op.M.toarray()]])
            e0 = np.r_[1., np.zeros(3)]
            e1 = np.r_[1., -a[:, 0]/model.ladder.inductances[0]]
            reduced = estimate.resistor_voltages[k, 0]*e0
            complement = reduced+estimate.correction_amplitude[k]*e1
            exact_e = np.r_[1.+.4j, -s*exact]
            true_sq = np.vdot(exact_e-reduced, augmented@(exact_e-reduced)).real
            comp_sq = np.vdot(complement-exact_e, augmented@(complement-exact_e)).real
            norm_sq = np.vdot(exact_e, augmented@exact_e).real
        np.testing.assert_allclose(estimate.squared_error_bound[k], true_sq+comp_sq, rtol=2e-12)
        assert true_sq <= estimate.squared_error_bound[k]*(1+1e-12)
        assert estimate.norm_lower[k] <= np.sqrt(norm_sq) <= estimate.norm_upper[k]


def test_requires_extra_coefficient_and_positive_frequency():
    model = CLNModel.from_operators(ScalarOperators(diags([2.]), diags([3.]), [2.], 4.), 1)
    with pytest.raises(ValueError, match='next resistance'):
        model.estimate_harmonic_error([1.], stages=1)
    with pytest.raises(ValueError, match='positive finite'):
        model.estimate_harmonic_error([0.], stages=1)


def test_package_exports_reference_the_single_cln_module():
    from scikit_femm_mor import CLNModel as ExportedModel, ScalarLadder, build_scalar_cln
    from cln import ScalarLadder as CanonicalLadder, build_scalar_cln as canonical_build
    assert ExportedModel is CLNModel
    assert ScalarLadder is CanonicalLadder
    assert build_scalar_cln is canonical_build
