"""Owned linear/frozen-secant snapshots for planar solid-conductor models.

M a_dot + K a = q v; i = g v - q.T a_dot.  M may be singular.
The bias export freezes nonlinear secant K; it is not a nonlinear trajectory.
This module never assembles into or mutates a caller's problem/solver.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, issparse
from skfem import Basis


def _vector(value):
    if np.iscomplexobj(value):
        raise ValueError("Expected real values, not complex phasors.")
    result = np.array(value, dtype=float, copy=True)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError("Expected a finite real vector.")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ScalarOperators:
    """Real sparse SISO operators; caller must establish K>0 and M>=0.

    The augmented conductivity form [[g,q.T],[q,M]] must be PSD.
    Electric sources are not assumed to belong to the continuous nodal space.
    """
    K: object
    M: object
    q: np.ndarray
    g: float
    free_dofs: object = None
    full_dof_count: int | None = None
    metadata: dict = field(default_factory=dict)
    conductivity_factor: object = None
    source_factor: object = None

    def __post_init__(self):
        for name in ('K', 'M'):
            original = getattr(self, name)
            if not issparse(original) or np.iscomplexobj(original):
                raise ValueError("K and M must be real sparse matrices.")
            matrix = csr_matrix(original, dtype=float, copy=True)
            matrix.sum_duplicates(); matrix.eliminate_zeros()
            if matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix.data)):
                raise ValueError("Expected finite square sparse operators.")
            difference = matrix-matrix.T
            if difference.nnz and np.max(abs(difference.data)) > 1e-12*max(np.max(abs(matrix.data), initial=0.), 1e-300):
                raise ValueError("K and M must be symmetric.")
            object.__setattr__(self, name, matrix)
        q = _vector(self.q)
        if not len(q) or self.K.shape != self.M.shape or self.K.shape[0] != len(q):
            raise ValueError("Operator/vector dimensions disagree or have no free DOFs.")
        if not np.isfinite(self.g) or self.g <= 0:
            raise ValueError("The voltage port must have positive finite DC conductance.")
        object.__setattr__(self, 'q', q)
        object.__setattr__(self, 'g', float(self.g))
        free = np.arange(len(q)) if self.free_dofs is None else np.array(self.free_dofs, dtype=int, copy=True)
        full = len(q) if self.full_dof_count is None else int(self.full_dof_count)
        if free.shape != q.shape or len(np.unique(free)) != len(q) or np.any((free < 0)|(free >= full)):
            raise ValueError("Invalid free/full DOF map.")
        free.setflags(write=False)
        object.__setattr__(self, 'free_dofs', free)
        object.__setattr__(self, 'full_dof_count', full)
        object.__setattr__(self, 'metadata', dict(self.metadata))
        if self.conductivity_factor is not None:
            Q = csr_matrix(self.conductivity_factor, dtype=float, copy=True)
            seed = _vector(self.source_factor)
            if Q.shape != (len(seed), len(q)) or not np.all(np.isfinite(Q.data)):
                raise ValueError("Invalid conductivity quadrature factor.")
            if not np.allclose(Q.T@seed, q, rtol=1e-11, atol=1e-13*max(np.linalg.norm(q), 1e-300)) or not np.isclose(seed@seed, self.g, rtol=1e-11):
                raise ValueError("Source quadrature does not match the declared port.")
            difference = Q.T@Q-self.M
            if difference.nnz and np.max(abs(difference.data)) > 1e-11*max(np.max(abs(self.M.data), initial=0.), 1e-300):
                raise ValueError("Quadrature factor does not reproduce M.")
            for array in (Q.data, Q.indices, Q.indptr):
                array.setflags(write=False)
            object.__setattr__(self, 'conductivity_factor', Q)
            object.__setattr__(self, 'source_factor', seed)
        for matrix in (self.K, self.M):
            for array in (matrix.data, matrix.indices, matrix.indptr):
                array.setflags(write=False)

    def lift(self, free_vector):
        """Lift native free coefficients with homogeneous Dirichlet values."""
        a = np.asarray(free_vector)
        if a.shape != self.q.shape:
            raise ValueError("Expected one native free-DOF vector.")
        result = np.zeros(self.full_dof_count, dtype=a.dtype)
        result[self.free_dofs] = a
        return result

    def current(self, voltage, derivative):
        """Passive terminal current [A] for matching voltage and FE derivative."""
        derivative = np.asarray(derivative)
        if derivative.shape != self.q.shape:
            raise ValueError("Expected one native free-DOF derivative vector.")
        return self.g*voltage-self.q@derivative


def uniform_conductor_resistance(*, length, area, conductivity):
    """Analytical DC resistance length/(sigma*area), in ohms."""
    values = np.array([length, area, conductivity], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Length, cross-section area and conductivity must be positive.")
    return float(length/(area*conductivity))






def from_scikit_femm(problem, port=None, *, dirichlet_dofs):
    """Owned single-port snapshot; preserve the original scalar API."""
    return _snapshot(problem, None if port is None else (port,),
                      dirichlet_dofs=dirichlet_dofs, multiple=False)


def from_scikit_femm_multiport(problem, ports=None, *, dirichlet_dofs):
    """Owned solid-port block snapshot in the caller's explicit port order."""
    return _snapshot(problem, ports, dirichlet_dofs=dirichlet_dofs, multiple=True)


def from_scikit_femm_bias(problem, potential, port=None, *, dirichlet_dofs,
                         external_fields=None):
    """Owned secant snapshot at an explicit memoryless planar P1 bias.

    The caller provides the converged static bias, native full A coefficients
    and any external material fields. Conductivity/port geometry stay static.
    This does not solve a bias, advance material state or linearize a trajectory.
    """
    return _snapshot(problem, None if port is None else (port,),
                     dirichlet_dofs=dirichlet_dofs, multiple=False,
                     bias_potential=potential, external_fields=external_fields)


def _snapshot(problem, ports, *, dirichlet_dofs, multiple,
              bias_potential=None, external_fields=None):
    """Snapshot an already prepared planar TIME model, in physical SI units.

    Call Solver.prepare_step on a MOR-owned model before this function, or
    use an already prepared caller model. All data copied here are read-only
    from the caller's perspective. Physical depth must equal active conductor
    length. Positive and negative port orientations are supported. No
    nonlinear/axisymmetric/stranded support is implied.
    """
    from scikit_femm.core.general import AnalysisDomain
    from scikit_femm.physics.magnetic.materials import LinearIsotropicModel
    from scikit_femm.physics.magnetic.forms import magnetic_sigma_current_integral_planar
    if problem.geomtype != 'planar' or AnalysisDomain(problem.domain) != AnalysisDomain.TIME or problem.polyord not in (1, 2, 3, 4):
        raise NotImplementedError("Only scalar planar P1--P4 TIME models are supported.")
    active = [c for c in problem.circuits.values() if c.enabled]
    if not multiple and len(active) != 1:
        raise NotImplementedError("Exactly one active solid port is required.")
    names = tuple(c.name for c in active) if ports is None else tuple(ports)
    if not names or len(set(names)) != len(names) or set(names) != {c.name for c in active}:
        raise ValueError("Select every active field circuit exactly once, in the desired port order.")
    circuits = [problem.circuits[name] for name in names]
    depth = float(problem.depth)
    length = depth
    orientations = np.asarray([float(c.orientation) for c in circuits])
    if not np.isfinite(length) or length <= 0 or not np.isfinite(depth) or depth <= 0:
        raise ValueError("Active conductor length and physical depth must be positive finite SI lengths.")
    if any(not np.isfinite(c.length) or not np.isclose(depth, c.length, rtol=1e-12, atol=0.) for c in circuits):
        raise NotImplementedError("For a physical planar segment require depth == active conductor length.")
    if any(c.conductor_model != 'solid' for c in circuits) or np.any(~np.isin(orientations, [-1., 1.])):
        raise NotImplementedError("Require solid ports with orientation +1 or -1.")
    if any(not (c.is_voltage_driven or c.is_current_driven) for c in circuits):
        raise ValueError("The selected port must have an enabled source.")
    basis = Basis(problem.skmesh, problem.elemtype)
    declared = []
    for name, boundary in problem.boundaries.items():
        model = boundary.model
        if model.boundary_type == 'probe':
            continue
        if model.boundary_type != 'constraint' or not hasattr(model, 'A0') or callable(model.A0) or np.ndim(model.A0) or model.A0 != 0:
            raise NotImplementedError("Only fixed zero Dirichlet and natural boundaries are supported.")
        if problem.boundary_runtime.get(name, {}).get('A0', 0.) != 0:
            raise NotImplementedError("Prepared boundary values must also be zero.")
        declared.extend(basis.get_dofs(name).all())
    D = np.unique(np.asarray(dirichlet_dofs, dtype=int))
    if not len(D) or not np.array_equal(D, np.unique(declared)):
        raise ValueError("Dirichlet DOFs must match the declared fixed boundaries.")
    K, M = problem.K_linear, problem.M_linear
    if M is None or (K is None and bias_potential is None):
        raise ValueError("Prepare the TIME model before taking an operator snapshot.")
    if bias_potential is not None:
        if problem.polyord != 1:
            raise NotImplementedError('Nonlinear secant snapshots currently require planar P1.')
        a = np.asarray(bias_potential)
        if a.shape != (basis.N,) or np.iscomplexobj(a) or not np.all(np.isfinite(a)) or np.any(a[D] != 0):
            raise ValueError('Provide finite real full bias coefficients with zero fixed values.')
        # Az explicit munkapontból számítjuk az anyagi mezőket; a hívó
        # solver.fields/runtime állapotát nem írjuk át egy ideiglenes bázisért.
        bmag = problem.compute_Bmag_elem(a)
        K = csr_matrix((basis.N, basis.N))
        supplied = dict(external_fields or {})
        for name, mat in problem.materials.items():
            if mat.is_history_dependent or set(mat.iteration_fields)-{'Bmag'}:
                raise NotImplementedError('Bias snapshot requires a memoryless Bmag-dependent law.')
            elems = problem.skmesh.subdomains[name]
            fields = {'Bmag': bmag[elems]} if 'Bmag' in mat.iteration_fields else {}
            for key in mat.external_fields:
                if key not in supplied:
                    raise ValueError(f'Explicit external field {key!r} is required.')
                value = np.asarray(supplied[key])
                fields[key] = value[elems] if value.shape == (problem.skmesh.nelements,) else value
            K = K+problem.assemble_material_stiffness(basis.with_elements(elems), mat, elems, fields=fields)
    from scipy.sparse.csgraph import connected_components
    _, labels = connected_components(K, directed=False)
    if set(labels[D]) != set(labels):
        raise ValueError("Each magnetic component needs a Dirichlet constraint.")
    port_materials = [set(c.materials) | {n for n, mat in problem.materials.items() if mat.circuit == c.name} for c in circuits]
    assigned = set()
    for materials in port_materials:
        if not materials or materials.difference(problem.materials) or assigned.intersection(materials):
            raise ValueError("Port material selection is missing, unknown or shared by multiple ports.")
        assigned.update(materials)
    q = np.zeros((basis.N, len(names)))
    values = {}
    rows, columns, entries, seeds = [], [], [], []
    offset = 0
    conductivity_rows = {}
    occupied = set()

    def conductivity(value, elems):
        if callable(value) or np.iscomplexobj(value):
            raise NotImplementedError("Conductivity must be static and real.")
        sigma = np.asarray(value, dtype=float)
        if sigma.ndim == 1 and len(sigma) == problem.skmesh.nelements:
            sigma = sigma[elems]
        if sigma.ndim == 1 and len(sigma) == len(elems):
            sigma = sigma[:, None]
        elif sigma.ndim != 0:
            raise ValueError("Conductivity must be scalar or a local/global one-dimensional element array.")
        if not np.all(np.isfinite(sigma)) or np.any(sigma < 0):
            raise ValueError("Require nonnegative finite conductivity.")
        return sigma

    for name, mat in problem.materials.items():
        if bias_potential is None and not isinstance(mat.constitutive_model, LinearIsotropicModel):
            raise NotImplementedError("Only constant isotropic reluctivity is supported.")
        if any(callable(x) or np.iscomplexobj(x) or np.any(np.asarray(x) != 0) for x in (mat.J, mat.gradV)):
            raise ValueError("Require J=0 and no extra material gradV; use the selected circuit port.")
        if name not in (problem.skmesh.subdomains or {}):
            raise ValueError("Each material must label its actual mesh cells.")
        elems = problem.skmesh.subdomains[name]
        if occupied.intersection(map(int, elems)):
            raise ValueError("Material cell selections must not overlap.")
        occupied.update(map(int, elems))
        sigma = conductivity(mat.Sigma, elems)
        runtime = problem.material_runtime.get(name, {})
        if not np.array_equal(conductivity(runtime.get('Sigma', mat.Sigma), elems), sigma):
            raise ValueError("Prepared conductivity differs from the static material.")
        if any(callable(runtime.get(key, 0.)) or np.any(np.asarray(runtime.get(key, 0.)) != 0) for key in ('J', 'gradV')):
            raise ValueError("Prepared material sources must not add an independent excitation.")
        values[name] = {'mu_H_per_m': getattr(mat.constitutive_model, 'mu', None),
                        'constitutive_model': type(mat.constitutive_model).__name__,
                        'sigma_S_per_m': float(sigma) if sigma.ndim == 0 else sigma.ravel().tolist()}
        if np.any(sigma > 0):
            local = basis.with_elements(problem.skmesh.subdomains[name])
            weight = np.sqrt(length*sigma*local.dx).ravel()
            nq = local.dx.shape[1]
            for k, shape in enumerate(local.basis):
                rows.append(offset+np.arange(len(weight)))
                columns.append(np.repeat(local.element_dofs[k], nq))
                entries.append(weight*np.asarray(shape[0]).ravel())
            seeds.append(np.column_stack([orientation*weight/length if name in materials else np.zeros(len(weight))
                                           for orientation, materials in zip(orientations, port_materials)]))
            conductivity_rows[name] = (offset, offset+len(weight))
            offset += len(weight)
        for index, materials in enumerate(port_materials):
            if name in materials:
                form_sigma = sigma.item() if sigma.ndim == 0 else sigma
                q[:, index] += magnetic_sigma_current_integral_planar.assemble(basis.with_elements(problem.skmesh.subdomains[name]), sigma=form_sigma)
    if len(occupied) != problem.skmesh.nelements:
        raise ValueError("Every mesh element must belong to exactly one material.")
    F = np.setdiff1d(np.arange(basis.N), D)
    Q = coo_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))), shape=(offset, basis.N)).tocsr() if entries else csr_matrix((0, basis.N))
    seed = np.concatenate(seeds) if seeds else np.empty((0, len(names)))
    metadata = {'ports': names, 'active_length_m': length, 'depth_m': depth,
                'orientations': orientations.tolist(), 'polyord': problem.polyord,
                'current_convention': 'orientation * integral_cross_section(J_z dS)', 'materials': values,
                'conductivity_rows': conductivity_rows}
    if bias_potential is not None:
        metadata['snapshot_kind'] = 'frozen_secant_bias'
    B, G = q[F]*orientations, np.diag(q.sum(axis=0)/length)
    if multiple:
        from .multiport import MultiportOperators
        return MultiportOperators(length*K[F][:, F], length*M[F][:, F], B, G,
                                   names, F, basis.N, metadata, Q[:, F], seed)
    metadata.update(port=names[0], orientation=float(orientations[0]))
    return ScalarOperators(length*K[F][:, F], length*M[F][:, F], B[:, 0], G[0, 0],
                           F, basis.N, metadata, Q[:, F], seed[:, 0])
