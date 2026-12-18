"""Small voltage-driven conducting-region example using native scikit-femm.

The mesh is generated in memory. SI units, zero initial field, unit planar
length/depth and a 0.3 V step are shared by FEM and CLN. This is a minimal
interface benchmark, not a reproduction of a published geometrical example.
Run from the checkout: python -B -m examples.voltage_driven_fem
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
from skfem import MeshTri
from scikit_femm.physics.magnetic import MagneticProblem, MagneticMaterial, LinearIsotropicModel, MagneticDirichletModel
from scikit_femm.core.general import AnalysisDomain, LengthUnit, Boundary
from scikit_femm.coupling.circuits import FieldCircuit, VoltageSource
from scikit_femm.solvers import Solver
from scikit_femm_mor import from_scikit_femm, build_scalar_cln, simulate_voltage

def make_problem(folder):
    mesh = MeshTri.init_tensor(np.linspace(0, .01, 5), np.linspace(0, .01, 5)).with_subdomains({'coil': lambda x: x[0]<.005, 'air': lambda x: x[0]>.005}).with_boundaries({'outer': lambda x: np.isclose(x[0], 0)|np.isclose(x[0], .01)|np.isclose(x[1], 0)|np.isclose(x[1], .01)})
    p = MagneticProblem(out_file=str(folder/'unused.csv'), mesh_file=str(folder/'unused.msh'))
    p.define_problem(0, LengthUnit.METERS, 'planar', domain=AnalysisDomain.TIME, depth=1., precision=1e-11)
    p.skmesh = mesh
    for name, sigma in [('coil', 4e7), ('air', 0.)]:
        p.add_material(MagneticMaterial(material_name=name, constitutive_model=LinearIsotropicModel(mu=4*np.pi*1e-7), Sigma=sigma, circuit='coil' if name == 'coil' else None))
    p.add_field_circuit(FieldCircuit(name='coil', materials=['coil'], source=VoltageSource(name='v', value=lambda t: .3 if t > 0 else 0.)))
    p.add_boundary(Boundary(name='outer', model=MagneticDirichletModel(A0=0.)))
    solver = Solver(p, times=np.arange(6)*.002, max_iter=2)
    solver.prepare_step(0)
    return p, solver


def main():
    folder = Path(__file__).resolve().parents[1]/'results/voltage_driven_fem'
    folder.mkdir(parents=True, exist_ok=True)
    problem, solver = make_problem(folder)
    operators = from_scikit_femm(problem, dirichlet_dofs=solver.D)
    history = np.asarray(solver.solve())
    ladder = build_scalar_cln(operators, 16, termination='last_resistor')
    trace = simulate_voltage(ladder, solver.steps, lambda t: .3 if t > 0 else 0.)
    reference = np.array([operators.current(.3,
        (history[k, operators.free_dofs]-history[k-1, operators.free_dofs])/.002)
        for k in range(1, len(history))])
    np.testing.assert_allclose(trace.current[1:], reference, rtol=1e-9, atol=1e-9)
    error = np.linalg.norm(trace.current[1:]-reference)/np.linalg.norm(reference)
    print(f'Voltage-driven FEM/CLN relative current error: {error:.3e}')


if __name__ == '__main__':
    main()
