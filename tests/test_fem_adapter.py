"""Compare the MOR snapshot with the real native voltage-driven FEM step."""
import numpy as np
import pytest
from skfem import MeshTri
from scikit_femm.physics.magnetic import MagneticProblem, MagneticMaterial, LinearIsotropicModel, MagneticDirichletModel
from scikit_femm.core.general import AnalysisDomain, LengthUnit, Boundary
from scikit_femm.coupling.circuits import FieldCircuit, VoltageSource
from scikit_femm.solvers import Solver
from scikit_femm.post.losses import JouleLossEvaluator
from scikit_femm_mor import from_scikit_femm, build_scalar_cln, simulate_voltage


def tiny_problem(tmp_path):
    mesh = MeshTri.init_tensor(np.linspace(0, .01, 5), np.linspace(0, .01, 5)).with_subdomains({'coil': lambda x: x[0]<.005, 'air': lambda x: x[0]>.005}).with_boundaries({'outer': lambda x: np.isclose(x[0], 0)|np.isclose(x[0], .01)|np.isclose(x[1], 0)|np.isclose(x[1], .01)})
    p = MagneticProblem(out_file=str(tmp_path/'unused.csv'), mesh_file=str(tmp_path/'unused.msh'))
    p.define_problem(0, LengthUnit.METERS, 'planar', domain=AnalysisDomain.TIME, depth=1., precision=1e-11)
    p.skmesh = mesh
    for name, sigma in [('coil', 4e7), ('air', 0.)]:
        p.add_material(MagneticMaterial(material_name=name, constitutive_model=LinearIsotropicModel(mu=4*np.pi*1e-7), Sigma=sigma, circuit='coil' if name == 'coil' else None))
    p.add_field_circuit(FieldCircuit(name='coil', materials=['coil'], source=VoltageSource(name='v', value=lambda t: .3 if t > 0 else 0.)))
    p.add_boundary(Boundary(name='outer', model=MagneticDirichletModel(A0=0.)))
    solver = Solver(p, times=np.arange(6)*.002, max_iter=2)
    solver.prepare_step(0)
    return p, solver


def test_snapshot_is_owned_and_has_the_native_derivative_current(tmp_path):
    p, solver = tiny_problem(tmp_path)
    fields = dict(p.fields); runtime = dict(p.material_runtime)
    operators = from_scikit_femm(p, dirichlet_dofs=solver.D)
    assert p.fields == fields and p.material_runtime == runtime
    assert not np.shares_memory(operators.K.data, p.K_linear.data)
    assert not np.shares_memory(operators.M.data, p.M_linear.data)
    assert np.any(np.diff(operators.M.indptr) == 0)
    history = np.asarray(solver.solve())
    derivative = (history[-1]-history[-2])/.002
    actual = operators.current(.3, derivative[operators.free_dofs])
    report = JouleLossEvaluator(p, materials=['coil']).evaluate(history[-1], previous=history[-2], dt=.002, convention='instantaneous')
    sample = report.samples['coil']
    assert actual == pytest.approx(np.sum(sample.weights*sample.conduction_current), rel=1e-12)
    # Last-R exact exhaustion captures the finite FE algebraic feedthrough.
    ladder = build_scalar_cln(operators, 16, termination='last_resistor')
    trace = simulate_voltage(ladder, solver.steps, lambda t: .3 if t > 0 else 0.)
    reference = np.array([operators.current(.3, (history[k, operators.free_dofs]-history[k-1, operators.free_dofs])/.002) for k in range(1, len(history))])
    np.testing.assert_allclose(trace.current[1:], reference, rtol=1e-9, atol=1e-9)


def test_adapter_rejects_unvalidated_depth_and_wrong_constraints(tmp_path):
    p, solver = tiny_problem(tmp_path)
    with pytest.raises(ValueError):
        from_scikit_femm(p, dirichlet_dofs=solver.D[:-1])
    p.depth = 2.
    with pytest.raises(NotImplementedError):
        from_scikit_femm(p, dirichlet_dofs=solver.D)
