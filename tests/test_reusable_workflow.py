"""General API on distinct FE orders, port names and physical scales."""
import numpy as np
import pytest
from scipy.sparse import diags
from skfem import MeshTri
from cln import CLNModel, ScalarOperators, uniform_conductor_resistance, from_scikit_femm
from scikit_femm.physics.magnetic import MagneticProblem, MagneticMaterial, LinearIsotropicModel, MagneticDirichletModel
from scikit_femm.core.general import AnalysisDomain, LengthUnit, Boundary
from scikit_femm.coupling.circuits import FieldCircuit, VoltageSource
from scikit_femm.solvers import Solver
from scikit_femm.post.losses import JouleLossEvaluator


def make_case(tmp_path, order, length, orientation, array_sigma=False):
    mesh = MeshTri.init_tensor(np.linspace(0, .01, 5), np.linspace(0, .01, 5)).with_subdomains({
        'feed_metal': lambda x: x[0]<.005, 'insulator': lambda x: x[0]>.005,
    }).with_boundaries({'far_field': lambda x: np.isclose(x[0], 0)|np.isclose(x[0], .01)|np.isclose(x[1], 0)|np.isclose(x[1], .01)})
    p = MagneticProblem(out_file=str(tmp_path/'unused.csv'), mesh_file=str(tmp_path/'unused.msh'))
    p.define_problem(0, LengthUnit.METERS, 'planar', domain=AnalysisDomain.TIME, polyord=order, depth=length, precision=1e-11)
    p.skmesh = mesh
    sigma = 4e7*(1+mesh.p[:, mesh.t].mean(axis=1)[0]/.01) if array_sigma else 4e7
    p.add_material(MagneticMaterial(material_name='feed_metal', constitutive_model=LinearIsotropicModel(mu=4*np.pi*1e-7), Sigma=sigma, circuit='terminal_A'))
    p.add_material(MagneticMaterial(material_name='insulator', constitutive_model=LinearIsotropicModel(mu=4*np.pi*1e-7), Sigma=0.))
    p.add_field_circuit(FieldCircuit(name='terminal_A', materials=['feed_metal'], source=VoltageSource(name='v', value=lambda t: .3 if t > 0 else 0.), length=length, orientation=orientation))
    p.add_boundary(Boundary(name='far_field', model=MagneticDirichletModel(A0=0.)))
    solver = Solver(p, times=np.arange(5)*.002, max_iter=2)
    solver.prepare_step(0)
    return p, solver


@pytest.mark.parametrize('order,length,orientation,array_sigma', [(1,.2,1,False), (2,.2,-1,True), (3,2.,1,True), (4,2.,-1,False)])
def test_common_workflow_has_physical_current_at_nonunit_length(tmp_path, order, length, orientation, array_sigma):
    p, solver = make_case(tmp_path, order, length, orientation, array_sigma)
    fields = dict(p.fields)
    model = CLNModel.from_solver(solver, 16, port='terminal_A', termination='last_resistor')
    inferred = from_scikit_femm(p, dirichlet_dofs=solver.D)
    assert inferred.metadata['port'] == 'terminal_A'
    np.testing.assert_allclose(inferred.q, model.operators.q)
    assert p.fields == fields
    assert model.operators.metadata['active_length_m'] == length
    if not array_sigma:
        expected = uniform_conductor_resistance(length=length, area=50e-6, conductivity=4e7)
        assert model.ladder.resistances[0] == pytest.approx(expected, rel=1e-12)
    history = np.asarray(solver.solve())
    current = np.array([model.operators.current(.3, (history[k, model.operators.free_dofs]-history[k-1, model.operators.free_dofs])/.002) for k in range(1, len(history))])
    report = JouleLossEvaluator(p, materials=['feed_metal']).evaluate(history[-1], previous=history[-2], dt=.002, convention='instantaneous')
    sample = report.samples['feed_metal']
    assert current[-1] == pytest.approx(orientation*np.sum(sample.weights*sample.conduction_current)/length, rel=1e-11)
    trace = model.simulate_voltage(solver.steps, lambda t: .3 if t > 0 else 0.)
    np.testing.assert_allclose(trace.current[1:], current, rtol=1e-7, atol=1e-8)
    assert np.max(abs(trace.power_balance_residual)) < 1e-8
    derivative = (history[-1]-history[-2])/.002
    a = history[-1, model.operators.free_dofs]
    da = derivative[model.operators.free_dofs]
    full_energy_rate = float(a@(model.operators.K@da))
    assert .3*current[-1] == pytest.approx(full_energy_rate+report.total, rel=1e-9, abs=1e-9)


def test_operator_workflow_is_independent_of_a_fem_geometry():
    operators = ScalarOperators(diags([2.]), diags([3.]), [2.], 4.)
    voltage = CLNModel.from_operators(operators, 1, termination='last_resistor')
    current = CLNModel.from_operators(operators, 1, initialization='current', termination='last_resistor')
    np.testing.assert_allclose(voltage.admittance([0, 1]), current.admittance([0, 1]))
    assert voltage.truncate(1).ladder.termination == 'last_inductor'
