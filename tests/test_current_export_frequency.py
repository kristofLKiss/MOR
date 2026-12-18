"""Export conductivity using the assembly frequency, not a stale default."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples'))


def test_native_frequency_override_preserves_physical_conductivity_mass():
    from skfem import MeshQuad, ElementQuad2, Basis
    from scikit_femm.physics.magnetic import (
        MagneticProblem, MagneticMaterial, LinearIsotropicModel, MagneticDirichletModel,
    )
    from scikit_femm.core.general import LengthUnit, Boundary
    from scikit_femm.solvers import Solver
    from scikit_femm_mor.magnetic_ports import from_scikit_femm_axisymmetric_current
    # Small native assembly fixture: independent of deleted TEAM36 scenario
    # modules, old output directories and a Gmsh installation.
    mesh=MeshQuad.init_tensor(np.linspace(.001,.031,7),np.linspace(0,.04,5))
    mesh=mesh.with_subdomains({'steel':lambda x:x[0]<.021,'coil':lambda x:x[0]>.021})
    mesh=mesh.with_boundaries({'outer':lambda x:np.isclose(x[0],.001)|np.isclose(x[0],.031)|np.isclose(x[1],0)|np.isclose(x[1],.04)})
    em=MagneticProblem()
    em.define_problem(50.,LengthUnit.METERS,'axi',dtype=complex,polyord=2)
    em.skmesh=mesh
    em.elemtype=ElementQuad2()
    em.add_material(MagneticMaterial(material_name='steel',constitutive_model=LinearIsotropicModel(mu=4e-4),Sigma=1e6))
    em.add_material(MagneticMaterial(material_name='coil',constitutive_model=LinearIsotropicModel(mu=4*np.pi*1e-7),Sigma=0.,J=1500./(.01*.04)))
    em.add_boundary(Boundary(name='outer',model=MagneticDirichletModel(A0=0.)))
    field=np.zeros(Basis(mesh,em.elemtype).N)
    exported=[]
    for frequency in [50.,400.]:
        omega=2*np.pi*frequency
        solver=Solver(em,omega=omega,initial_solution=field)
        solver.prepare_step(0);solver.update_iteration_fields(field)
        matrix,rhs,fixed,prescribed=solver.assemble_system(u_iter=field)
        exported.append(from_scikit_femm_axisymmetric_current(em,matrix,rhs,
            source_current=1500.,dirichlet_dofs=fixed,prescribed_values=prescribed,
            mirror_factor=2.,omega=omega))
    delta=exported[0].M-exported[1].M
    assert np.max(abs(delta.data),initial=0)<1e-12*np.max(abs(exported[0].M.data))
    delta=exported[0].K-exported[1].K
    assert np.max(abs(delta.data),initial=0)<1e-12*np.max(abs(exported[0].K.data))
