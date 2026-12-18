"""PI20 current-initialized CLN for winding and virtual magnetic ports.

M a_dot + K a = B u, lambda=B.T a. There is no fictitious DC G at
Neumann ports. This formulation differs from solid voltage-driven ports.
"""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import splu
from .multiport import _owned


@dataclass(frozen=True)
class CurrentPortOperators:
    """Owned sparse constrained linear magnetic-current port operators.

    Caller establishes K>0, M>=0 and the physical load/dual-flux units.
    Electrical/gauge constraints must already be resolved. Static only.
    """
    K: object
    M: object
    B: np.ndarray
    port_names: tuple
    free_dofs: object = None
    full_dof_count: int | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ('K', 'M'):
            matrix = getattr(self, name)
            if not issparse(matrix) or np.iscomplexobj(matrix):
                raise ValueError('Current-port K/M must be real sparse matrices.')
            matrix = csr_matrix(matrix, dtype=float, copy=True)
            matrix.sum_duplicates(); matrix.eliminate_zeros()
            if matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix.data)):
                raise ValueError('Current-port matrices must be finite square matrices.')
            delta = matrix-matrix.T
            if delta.nnz and np.max(abs(delta.data)) > 1e-11*max(np.max(abs(matrix.data), initial=0), 1e-300):
                raise ValueError('Current-port K/M must be symmetric.')
            object.__setattr__(self, name, matrix)
        names, B = tuple(self.port_names), _owned(self.B)
        if not names or len(set(names)) != len(names) or B.shape != (self.K.shape[0], len(names)) or self.K.shape != self.M.shape:
            raise ValueError('Current-port dimensions or names disagree.')
        free = np.arange(len(B)) if self.free_dofs is None else np.array(self.free_dofs, dtype=int, copy=True)
        count = len(B) if self.full_dof_count is None else int(self.full_dof_count)
        if free.shape != (len(B),) or len(np.unique(free)) != len(free) or np.any(free < 0) or np.any(free >= count):
            raise ValueError('Invalid current-port homogeneous lifting map.')
        free.setflags(write=False)
        object.__setattr__(self, 'B', B)
        object.__setattr__(self, 'port_names', names)
        object.__setattr__(self, 'free_dofs', free)
        object.__setattr__(self, 'full_dof_count', count)
        object.__setattr__(self, 'metadata', dict(self.metadata))


@dataclass(frozen=True)
class CurrentPortTrace:
    times: np.ndarray
    current: np.ndarray
    flux: np.ndarray
    voltage: np.ndarray
    branch_currents: np.ndarray
    magnetic_energy: np.ndarray
    joule_power: np.ndarray
    be_dissipation: np.ndarray
    power_balance_residual: np.ndarray
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CurrentCLNModel:
    """CLN-generated magnetic coordinates, stored as a small descriptor.

    The descriptor preserves algebraic static modes when M is singular.
    The basis is generated only by the published Cauer recurrence.
    """
    operators: CurrentPortOperators
    inductances: np.ndarray
    resistances: np.ndarray
    reduced_mass: np.ndarray
    reduced_stiffness: np.ndarray
    reduced_load: np.ndarray
    magnetic_basis: object = None
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ('inductances', 'resistances', 'reduced_mass', 'reduced_stiffness', 'reduced_load'):
            object.__setattr__(self, name, _owned(getattr(self, name)))
        if self.magnetic_basis is not None:
            object.__setattr__(self, 'magnetic_basis', _owned(self.magnetic_basis))
        object.__setattr__(self, 'diagnostics', dict(self.diagnostics))

    @property
    def ports(self):
        return len(self.operators.port_names)

    @property
    def stages(self):
        return len(self.inductances)

    def truncate(self, stages):
        if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or not 1 <= stages <= self.stages:
            raise ValueError('Unavailable current-driven stage count.')
        size = stages*self.ports
        basis = None if self.magnetic_basis is None else self.magnetic_basis[:, :size]
        return type(self)(self.operators, self.inductances[:stages], self.resistances[:stages],
            self.reduced_mass[:size, :size], self.reduced_stiffness[:size, :size],
            self.reduced_load[:size], basis, self.diagnostics)

    def simulate_current(self, times, current):
        """Zero-state right-endpoint BE; v=d(lambda)/dt, not winding IR drop."""
        times = _owned(times)
        values = _owned([current(t) for t in times] if callable(current) else current)
        if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0) or values.shape != (len(times), self.ports):
            raise ValueError('Supply increasing times and ordered current vectors.')
        if np.any(values[0] != 0):
            raise ValueError('This zero-state simulation requires zero initial input current.')
        start = perf_counter()
        M, K, B = self.reduced_mass, self.reduced_stiffness, self.reduced_load
        states = np.zeros((len(times), len(K)))
        for k, dt in enumerate(np.diff(times), 1):
            states[k] = np.linalg.solve(K+M/dt, B@values[k]+M@states[k-1]/dt)
        flux = states@B
        voltage = np.zeros_like(flux)
        voltage[1:] = np.diff(flux, axis=0)/np.diff(times)[:, None]
        increment = np.diff(states, axis=0)
        derivative = increment/np.diff(times)[:, None]
        energy = .5*np.sum(states*(states@K), axis=1)
        loss = np.sum(derivative*(derivative@M), axis=1)
        numerical = .5*np.sum(increment*(increment@K), axis=1)/np.diff(times)
        balance = np.sum(values[1:]*voltage[1:], axis=1)-loss-np.diff(energy)/np.diff(times)-numerical
        return CurrentPortTrace(times, values, flux, voltage, states, energy, loss, numerical, balance,
            {'online_seconds': perf_counter()-start, 'voltage': 'magnetic flux derivative, no winding resistance'})

    def impedance(self, frequencies):
        """Peak phasors, exp(+j omega t); mixed-port units follow the duals."""
        frequencies = _owned(frequencies)
        if frequencies.ndim != 1 or np.any(frequencies < 0):
            raise ValueError('Frequencies must be a nonnegative one-dimensional array.')
        return np.asarray([1j*2*np.pi*f*self.reduced_load.T@np.linalg.solve(
            self.reduced_stiffness+1j*2*np.pi*f*self.reduced_mass, self.reduced_load) for f in frequencies])

    def reconstruct_potential(self, branch_currents, *, full=True):
        if self.magnetic_basis is None:
            raise ValueError('Reconstruction requires retained CLN fields.')
        states = _owned(branch_currents)
        if states.ndim < 1 or states.shape[-1] != self.magnetic_basis.shape[1]:
            raise ValueError('Expected trailing stage-major magnetic coordinates.')
        free = states@self.magnetic_basis.T
        if not full:
            return free
        result = np.zeros(states.shape[:-1]+(self.operators.full_dof_count,))
        result[..., self.operators.free_dofs] = free
        return result


def build_current_cln(operators, stages, *, retain_basis=True, breakdown_tolerance=1e-12):
    """PI20 (5)–(8),(24) current initialization, no artificial port conductance."""
    if not isinstance(operators, CurrentPortOperators):
        raise TypeError('Expected CurrentPortOperators.')
    if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 1:
        raise ValueError('stages must be a positive integer.')
    if not np.isfinite(breakdown_tolerance) or breakdown_tolerance <= 0:
        raise ValueError('breakdown_tolerance must be positive.')
    start = perf_counter()
    K, M, B = operators.K, operators.M, operators.B
    lu = splu(K.tocsc())
    p = B.shape[1]
    blocks, inductances, resistances = [], [], []
    A, E = lu.solve(B), np.zeros_like(B)
    reason = 'requested_order'
    first_L, first_G = None, None
    for n in range(stages):
        # Az új mezőblokkot a már kiszámolt CLN-módusokhoz képest
        # mágneses energiában ortogonalizáljuk; a portok nem keverednek át.
        for _ in range(2):
            for older, L in zip(blocks, inductances):
                A -= older@cho_solve(cho_factor(L), older.T@(K@A))
        L = A.T@(K@A); L = .5*(L+L.T)
        if first_L is None:
            first_L = L.copy()
        scale = np.sqrt(np.maximum(np.diag(first_L), 1e-300))
        rank = np.count_nonzero(np.linalg.eigvalsh(L/np.outer(scale, scale)) > breakdown_tolerance)
        if rank < p:
            if not blocks:
                raise ArithmeticError('Dependent magnetic current ports; choose independent inputs.')
            reason = 'magnetic_block_rank_loss'
            break
        blocks.append(A.copy()); inductances.append(L)
        # A Faraday-lépés után az elektromos módus M-normája adja a
        # következő R-blokkot. Nulla/részleges rangnál nincs pszeudoinverz.
        E = E-cho_solve(cho_factor(L), A.T).T
        G = E.T@(M@E); G = .5*(G+G.T)
        if first_G is None:
            first_G = G.copy()
        scale = np.sqrt(np.maximum(np.diag(first_G), 1e-300))
        eigenvalues = np.linalg.eigvalsh(G/np.outer(scale, scale))
        if eigenvalues[0] < -breakdown_tolerance:
            raise ArithmeticError('Negative current-port electric norm.')
        rank = np.count_nonzero(eigenvalues > breakdown_tolerance)
        if rank < p:
            reason = 'electric_block_exhaustion' if rank == 0 else 'electric_block_rank_loss'
            break
        R = cho_solve(cho_factor(G), np.eye(p))
        resistances.append(R)
        if n+1 < stages:
            A = A+lu.solve(M@E@R)
    U = np.column_stack(blocks)
    Mr, Kr, Br = U.T@(M@U), U.T@(K@U), U.T@B
    diagnostics = {'source': 'PI20 (5)-(8),(24), current-first CLN', 'requested_stages': int(stages),
        'actual_stages': len(inductances), 'stop_reason': reason,
        'representation': 'CLN-generated current descriptor; last-R when complete electric blocks exist',
        'offline_seconds': perf_counter()-start, 'basis_bytes': U.nbytes if retain_basis else 0,
        'small_operator_bytes': Mr.nbytes+Kr.nbytes+Br.nbytes}
    return CurrentCLNModel(operators, np.asarray(inductances), np.asarray(resistances).reshape(-1, p, p),
        .5*(Mr+Mr.T), .5*(Kr+Kr.T), Br, U if retain_basis else None, diagnostics)


def assemble_neumann_ports(basis, facets, profiles, *, depth=1., intorder=None):
    """Native planar facet loads for explicit profiles g_j(x); dual=B.T*A.

    Profile callables take native coordinates (2,nfacets,nquad) and return
    sampled real g per unit input. This is a static spatial map, not a
    time-callable boundary parameter. Outward-reaction signs belong to caller.
    """
    from skfem import FacetBasis
    from scikit_femm.physics.magnetic import magnetic_neumann_rhs
    if not np.isfinite(depth) or depth <= 0 or not profiles:
        raise ValueError('Provide positive physical depth and ordered profiles.')
    fbasis = FacetBasis(basis.mesh, basis.elem, facets=facets, intorder=intorder)
    coordinates = np.asarray(fbasis.global_coordinates())
    columns = []
    for profile in profiles:
        values = _owned(profile(coordinates) if callable(profile) else profile)
        columns.append(depth*magnetic_neumann_rhs.assemble(fbasis, g=values))
    return np.column_stack(columns)


def from_scikit_femm_axisymmetric_current(problem, matrix, rhs, *,
        source_current, dirichlet_dofs, port_name='winding', mirror_factor=1.,
        prescribed_values=None, omega=None):
    """Own a frozen native axisymmetric harmonic impressed-current snapshot.

    Caller assembles the actual secant system at a declared material state:
    matrix=K+j*omega*M and rhs=b*source_current. This function only copies
    and constrains it; it never prepares, assembles or mutates the FEM model.
    Pass ``omega`` when Solver overrides problem.omega: conductivity must
    be extracted using the frequency that actually assembled this matrix.
    Homogeneous essential/gauge conditions must already be established.
    No circuit/gradV elimination or effective-BH conversion is inferred.

    Native A_phi operators already contain 2*pi*r. A mirror_factor of two
    scales K, M AND b to represent the full symmetric device, preserving A
    while doubling flux linkage, induced voltage, energy and power. The
    imposed current is unchanged. Do not apply another planar depth factor.
    The resulting real K/M represent a LINEAR frozen state, even when the
    original material law is nonlinear. Harmonic input RMS/peak must match
    the caller's output normalization; impedance itself is independent of it.
    """
    from scikit_femm.core.general import AnalysisDomain
    from skfem import Basis
    if problem.geomtype != 'axi' or AnalysisDomain(problem.domain) != AnalysisDomain.FREQUENCY:
        raise NotImplementedError('Require an axisymmetric harmonic A_phi snapshot.')
    if problem.circuits:
        raise NotImplementedError('Resolve circuit constraints before impressed-current export.')
    omega = float(problem.omega if omega is None else omega)
    if not np.isfinite(omega) or omega <= 0:
        raise ValueError('Require positive native angular frequency.')
    if not np.isscalar(source_current) or np.iscomplexobj(source_current) or not np.isfinite(source_current) or source_current == 0:
        raise ValueError('Use a finite nonzero real source-current phasor amplitude.')
    if not np.isscalar(mirror_factor) or not np.isfinite(mirror_factor) or mirror_factor <= 0:
        raise ValueError('Require positive explicitly declared device multiplicity.')
    n = Basis(problem.skmesh, problem.elemtype).N
    if not issparse(matrix) or matrix.shape != (n, n):
        raise ValueError('Supply the native sparse uncondensed field-only system.')
    values = np.asarray(rhs)
    if values.shape != (n,) or not np.all(np.isfinite(values)) or np.any(values.imag != 0):
        raise ValueError('Require a finite real-phase impressed-source load vector.')
    # The RHS must scale only the impressed winding J. Extra electrostatic
    # gradients would require their own circuit and power-dual derivation.
    for name, material in problem.materials.items():
        runtime = problem.material_runtime.get(name, {})
        gradient = runtime.get('gradV', material.gradV)
        if callable(gradient) or np.any(np.asarray(gradient) != 0):
            raise NotImplementedError('Export pure impressed-current sources without gradV.')
        source = runtime.get('J', material.J)
        if callable(source):
            raise ValueError('Evaluate impressed material current before export.')
        if np.any(np.asarray(source) != 0):
            sigma = runtime.get('Sigma', material.Sigma)
            if callable(sigma) or np.any(np.asarray(sigma) != 0):
                raise NotImplementedError('Impressed source regions must have Sigma=0.')
    fixed = np.unique(np.asarray(dirichlet_dofs, dtype=int))
    if not len(fixed) or np.any(fixed < 0) or np.any(fixed >= n):
        raise ValueError('Provide the actual homogeneous native axis/essential constraints.')
    if prescribed_values is not None:
        prescribed = np.asarray(prescribed_values)
        if prescribed.shape != (n,) or np.any(prescribed[fixed] != 0):
            raise NotImplementedError('Nonzero essential lifting is not supported.')
    free = np.setdiff1d(np.arange(n), fixed)
    # Separate the physical real conductivity mass from the assembled jωM.
    # Both slices remain sparse; dense work is confined to the thin load.
    frozen = matrix.tocsr()[free][:, free]
    K = mirror_factor*frozen.real
    M = mirror_factor*frozen.imag/omega
    B = (mirror_factor*values.real[free]/source_current)[:, None]
    return CurrentPortOperators(K, M, B, (port_name,), free, n,
        {'formulation': 'axisymmetric A_phi; frozen M*a_dot+K*a=b*i',
         'native_omega_rad_s': omega, 'mirror_factor': float(mirror_factor),
         'source_current_amplitude_A': float(source_current),
         'scope': 'frozen real secant; no nonlinear evolution or temperature update',
         'metric': 'native 2*pi*(r+1e-10), no planar depth',
         'voltage': 'induced winding voltage, no winding ohmic drop'})


def from_scikit_femm_current(problem, full_loads, port_names, *, dirichlet_dofs):
    """Snapshot prepared planar linear TIME matrices and explicit native B.

    Default source waveforms are not captured: caller supplies and validates
    the full load map. No FieldCircuit elimination or cage topology inference.
    """
    from skfem import Basis
    from scikit_femm.core.general import AnalysisDomain
    from scikit_femm.physics.magnetic import LinearIsotropicModel
    if problem.geomtype != 'planar' or AnalysisDomain(problem.domain) != AnalysisDomain.TIME:
        raise NotImplementedError('Magnetic current snapshots require planar TIME models.')
    if problem.circuits:
        raise NotImplementedError('Resolve electrical circuit constraints before magnetic current export.')
    if any(not isinstance(mat.constitutive_model, LinearIsotropicModel) or callable(mat.Sigma) or mat.is_mass_nonlinear for mat in problem.materials.values()):
        raise NotImplementedError('Current-port snapshots require static linear isotropic materials.')
    for name, material in problem.materials.items():
        cells = problem.skmesh.subdomains[name]
        def localized(value):
            if callable(value) or np.iscomplexobj(value):
                raise NotImplementedError('Conductivity must be static and real.')
            value = np.asarray(value, dtype=float)
            if value.shape == (problem.skmesh.nelements,):
                value = value[cells]
            if value.ndim and value.shape != (len(cells),):
                raise ValueError('Use scalar or elementwise static conductivity.')
            if not np.all(np.isfinite(value)) or np.any(value < 0):
                raise ValueError('Conductivity must be finite and nonnegative.')
            return value
        sigma = localized(material.Sigma)
        runtime = problem.material_runtime.get(name, {})
        if not np.array_equal(sigma, localized(runtime.get('Sigma', material.Sigma))):
            raise ValueError('Prepared conductivity differs from the static material.')
        for value in (material.gradV, runtime.get('gradV', 0.)):
            if callable(value) or np.any(np.asarray(value) != 0):
                raise NotImplementedError('Resolve electric-gradient/circuit ports separately.')
    basis = Basis(problem.skmesh, problem.elemtype)
    D = np.unique(np.asarray(dirichlet_dofs, dtype=int))
    declared = []
    for name, boundary in problem.boundaries.items():
        model = boundary.model
        if model.boundary_type == 'constraint':
            if not hasattr(model, 'A0') or callable(model.A0) or np.ndim(model.A0) or model.A0 != 0:
                raise NotImplementedError('Require fixed homogeneous Dirichlet constraints.')
            declared.extend(basis.get_dofs(name).all())
    if not len(D) or not np.array_equal(D, np.unique(declared)):
        raise ValueError('Supply the actual declared homogeneous native constraints.')
    if problem.K_linear is None or problem.M_linear is None:
        raise ValueError('Prepare native TIME matrices first.')
    from scipy.sparse.csgraph import connected_components
    _, labels = connected_components(problem.K_linear, directed=False)
    if set(labels[D]) != set(labels):
        raise ValueError('Each magnetic component needs its actual essential/gauge constraint.')
    depth = float(problem.depth)
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError('Require positive physical depth.')
    B = _owned(full_loads)
    if B.shape != (basis.N, len(port_names)):
        raise ValueError('Full physical load columns must use native DOF order.')
    free = np.setdiff1d(np.arange(basis.N), D)
    return CurrentPortOperators(depth*problem.K_linear[free][:, free], depth*problem.M_linear[free][:, free],
        B[free], tuple(port_names), free, basis.N,
        {'depth_m': depth, 'formulation': 'M*A_dot+K*A=B*u; lambda=B.T*A',
         'electrical_constraints': 'none exported; caller must resolve cage/bar circuits separately'})
