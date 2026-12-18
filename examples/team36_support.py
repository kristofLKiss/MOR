"""Shared TEAM36 adapters.

Install this package and scikit-femm before running examples. TEAM36 also
requires the compatible scikit-femm examples/team36/team36.py source file;
pass its absolute path through --fem-example. Input checkpoints are generated
by a preceding native or hybrid run. No reference data are distributed here.
All example outputs are written inside this repository's results directory.
Tested coordinator SHA256: e720f6bef7a65cf53b9caa25bbacd76c1eba64956887deae0ce74c544fc20300.
The compatible coordinator includes local changes beyond its released revision;
a matching upstream source snapshot is required for exact reproduction.
"""
from pathlib import Path
from time import perf_counter
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import numpy as np
from skfem import Basis
from scikit_femm.solvers import Solver
from scikit_femm.post.losses import JouleLossEvaluator
from scikit_femm_mor.magnetic_ports import from_scikit_femm_axisymmetric_current
from scikit_femm_mor.shifted_cln import build_shifted_cln

FEM_EXAMPLE = None

def configure(path):
    global FEM_EXAMPLE
    FEM_EXAMPLE = Path(path).resolve()
    if not FEM_EXAMPLE.is_file():
        raise FileNotFoundError(FEM_EXAMPLE)

def native():
    if FEM_EXAMPLE is None:
        raise ValueError('Provide --fem-example /path/to/scikit-femm/examples/team36/team36.py')
    spec = importlib.util.spec_from_file_location('mor_team36_native', FEM_EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = ('mesh_configuration', 'publication_times', 'steel_mesh_policy',
                'build_team36', 'load_saved_state', 'saved_seed_regions',
                'coupling', 'solve_magnetic_state', 'local_plan', 'remesh_state',
                'magnetic_seed', 'transfer_joule_source', 'RecycledLUSolver',
                '_save_state', '_fingerprint', '_thermal_mesh_hash', '_output_lock')
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError('Incompatible native TEAM36 coordinator; missing: '+', '.join(missing))
    return module, FEM_EXAMPLE

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def output_directory(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT / 'results'):
        raise ValueError('Write generated artifacts below this checkout/results')
    path.mkdir(parents=True, exist_ok=True)
    return path

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def restore(base, reference, step, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'restore.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log):
            return base.load_saved_state(reference, step, mesh_directory=folder / 'mesh')


def frozen_operator(setup, field):
    # Explicit Picard assembly is the native SECANT weak form, never the tangent.
    solver = Solver(setup.em, initial_solution=field, nonlinear_method='picard')
    solver.prepare_step(0)
    solver.update_iteration_fields(field)
    matrix, rhs, fixed, prescribed = solver.assemble_system(u_iter=field)
    return from_scikit_femm_axisymmetric_current(setup.em, matrix, rhs,
        source_current=setup.params.current_rms_a, dirichlet_dofs=fixed,
        prescribed_values=prescribed, mirror_factor=2.)


def heat_output(base, setup, field):
    report = JouleLossEvaluator(setup.em, materials=setup.billet_names).evaluate(field, convention='rms')
    transfer_error = base.transfer_joule_source(setup, report)
    return setup.source.values.copy(), float(2 * report.total), transfer_error


def source_grams(base, setup, op, U):
    """Native positive quadrature, followed by the native P0 overlap map.

    Only small per-cell matrices are dense. No full-order dense matrix,
    output SVD, field sampling approximation, or global power rescaling.
    """
    evaluator = JouleLossEvaluator(setup.em, materials=setup.billet_names)
    zero = evaluator.evaluate(np.zeros(op.full_dof_count), convention='rms')
    full = np.zeros((op.full_dof_count, U.shape[1]))
    full[op.free_dofs] = U
    grams = np.zeros((setup.em.skmesh.nelements, U.shape[1], U.shape[1]))
    for name, basis in evaluator.bases.items():
        cells = setup.em.skmesh.subdomains[name]
        sigma = np.asarray(setup.em.material_runtime.get(name, {}).get(
            'Sigma', setup.em.materials[name].Sigma))
        if sigma.ndim == 0:
            sigma = np.full(len(cells), sigma)
        elif sigma.shape == (setup.em.skmesh.nelements,):
            sigma = sigma[cells]
        weights = zero.samples[name].weights
        values = np.stack([np.asarray(basis.interpolate(full[:, k]))
                           for k in range(U.shape[1])], axis=-1)
        grams[cells] = np.einsum('eqi,eq,eqj->eij', values,
            weights*sigma[:, None], values, optimize=True) / weights.sum(axis=1)[:, None, None]
    count = U.shape[1]
    return (base.coupling(setup)[0] @ grams[setup.em_cells].reshape(-1, count*count)).reshape(-1, count, count)


def errors(q,reference,volumes):
    p=float(volumes@q); pf=float(volumes@reference)
    return dict(power_signed=p/pf-1, power_abs=abs(p/pf-1),
        source_L2=float(np.sqrt(volumes@((q-reference)**2)/(volumes@(reference**2)))))


def output(base,setup,a,frequency):
    report=JouleLossEvaluator(setup.em,materials=setup.billet_names).evaluate(
        a,omega=2*np.pi*frequency,convention='rms')
    transfer=base.transfer_joule_source(setup,report)
    return setup.source.values.copy(),float(2*report.total),transfer


def solve(base,setup,t,seed,frequency,linear=None):
    """Native temperature/material update plus supported frequency override.

    Warm-start Newton matches the native continuation settings; no monkey patch.
    The restored native initial field supplies the cold-state warm start too.
    """
    em,p=setup.em,setup.params
    temp=np.full(em.skmesh.nelements,p.initial_temperature_c+273.15)
    temp[setup.em_cells]=base.magnetic_temperatures(setup,t)
    em.fields['T']=temp
    for name in setup.billet_names:
        em.materials[name].Sigma=setup.conductivity(temp[em.skmesh.subdomains[name]])
    solver=base.Solver(em,omega=2*np.pi*frequency,initial_solution=seed,
        max_iter=p.max_iter,relaxation=.1,adaptive_relaxation=False,
        nonlinear_method=p.em_method,linear_solver=linear)
    a=solver.solve_step(0)
    report=dict(solver.step_reports[-1])
    if not report['converged']:raise ArithmeticError('Nonlinear reference did not converge')
    return a,report


def timed(fn,repeats=1):
    durations=[]
    for _ in range(repeats):
        tick=perf_counter();value=fn();durations.append(perf_counter()-tick)
    return value,dict(median_s=float(np.median(durations)),samples_s=durations)


def freeze(setup,a,frequency):
    solver=Solver(setup.em,omega=2*np.pi*frequency,
        initial_solution=a,nonlinear_method='picard')
    solver.prepare_step(0);solver.update_iteration_fields(a)
    matrix,rhs,fixed,prescribed=solver.assemble_system(u_iter=a)
    return from_scikit_femm_axisymmetric_current(setup.em,matrix,rhs,
        source_current=setup.params.current_rms_a,dirichlet_dofs=fixed,
        prescribed_values=prescribed,mirror_factor=2.,omega=2*np.pi*frequency)
