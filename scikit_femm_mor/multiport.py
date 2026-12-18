"""Field-based matrix Cauer networks, Matsuo et al. (2020), (5)--(18).

Full reciprocal R/L blocks retain mutual coupling. Stage-major reduced states
are physical inductor-port currents. No scalar error bound is extrapolated.
"""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.sparse.linalg import splu
from .fem_adapter import ScalarOperators
from .simulation import VoltageTrace


def _owned(value):
    if np.iscomplexobj(value):
        raise ValueError('Expected real static matrices.')
    result = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError('Expected finite matrices.')
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MultiportOperators:
    """Sparse constrained M*a_dot+K*a=B*v; passive i=G*v-B.T*a_dot.

    K>0, M>=0 and [[G,B.T],[B,M]]>=0 must follow from the formulation.
    port_names fixes signal order; geometric constraints are already resolved.
    """
    K: object
    M: object
    B: np.ndarray
    G: np.ndarray
    port_names: tuple
    free_dofs: object = None
    full_dof_count: int | None = None
    metadata: dict = field(default_factory=dict)
    conductivity_factor: object = None
    source_factor: object = None

    def __post_init__(self):
        B, G = _owned(self.B), _owned(self.G)
        names = tuple(self.port_names)
        p = len(names)
        if p < 1 or len(set(names)) != p or B.ndim != 2 or B.shape[1] != p or G.shape != (p, p):
            raise ValueError('Invalid ordered port block dimensions/names.')
        if not np.allclose(G, G.T, rtol=1e-12, atol=0.):
            raise ValueError('The DC port conductance must be symmetric.')
        cho_factor(G)
        source = None if self.source_factor is None else _owned(self.source_factor)
        if self.conductivity_factor is not None and (source is None or source.ndim != 2 or source.shape[1] != p):
            raise ValueError('The electric source factor must have one column per port.')
        # Az egyportos pillanatkép meglévő ellenőrzése és másolása a közös
        # ritka FEM-operátorokra egyszer fut le; ez nem skalár portredukció.
        base = ScalarOperators(self.K, self.M, B[:, 0], G[0, 0], self.free_dofs,
                               self.full_dof_count, self.metadata,
                               self.conductivity_factor,
                               None if source is None else source[:, 0])
        if base.K.shape[0] != B.shape[0]:
            raise ValueError('FE and port block dimensions disagree.')
        if base.conductivity_factor is not None:
            Q = base.conductivity_factor
            if not np.allclose(Q.T@source, B, rtol=1e-11, atol=1e-13*max(np.linalg.norm(B), 1e-300)) or not np.allclose(source.T@source, G, rtol=1e-11, atol=1e-13*max(np.linalg.norm(G), 1e-300)):
                raise ValueError('Quadrature factors do not reproduce the port blocks.')
        for name in ('K', 'M', 'free_dofs', 'full_dof_count', 'conductivity_factor'):
            object.__setattr__(self, name, getattr(base, name))
        object.__setattr__(self, 'B', B)
        object.__setattr__(self, 'G', G)
        object.__setattr__(self, 'port_names', names)
        object.__setattr__(self, 'source_factor', source)
        object.__setattr__(self, 'metadata', dict(self.metadata))

    def current(self, voltage, derivative):
        """Ordered passive physical currents [A]."""
        return self.G@np.asarray(voltage)-self.B.T@np.asarray(derivative)

    def lift(self, free_vector):
        """Homogeneous lifting, preserving optional trailing vector columns."""
        value = np.asarray(free_vector)
        if value.shape[0] != len(self.free_dofs):
            raise ValueError('Expected the constrained FE vector dimension.')
        result = np.zeros((self.full_dof_count,)+value.shape[1:], dtype=value.dtype)
        result[self.free_dofs] = value
        return result


@dataclass(frozen=True)
class MatrixLadder:
    """Full SPD R/L port blocks; basis columns ordered by stage then port."""
    resistances: np.ndarray
    inductances: np.ndarray
    port_names: tuple
    termination: str = 'last_inductor'
    initialization: str = 'voltage'
    magnetic_basis: object = None
    diagnostics: dict | None = None

    def __post_init__(self):
        names = tuple(self.port_names)
        r, l = _owned(self.resistances), _owned(self.inductances)
        p = len(names)
        if self.termination not in ('last_inductor', 'last_resistor') or r.shape != (len(l)+(self.termination == 'last_resistor'), p, p) or l.ndim != 3 or l.shape[1:] != (p, p) or len(l) < 1:
            raise ValueError('Invalid matrix ladder dimensions/termination.')
        for coefficient in (*r, *l):
            if not np.allclose(coefficient, coefficient.T, rtol=1e-11, atol=1e-14*np.max(abs(coefficient))):
                raise ValueError('R/L blocks must be symmetric.')
            cho_factor(coefficient)
        object.__setattr__(self, 'port_names', names)
        object.__setattr__(self, 'resistances', r)
        object.__setattr__(self, 'inductances', l)
        if self.magnetic_basis is not None:
            basis = _owned(self.magnetic_basis)
            if basis.ndim != 2 or basis.shape[1] != len(l)*p:
                raise ValueError('Invalid block magnetic reconstruction basis.')
            object.__setattr__(self, 'magnetic_basis', basis)
        object.__setattr__(self, 'diagnostics', dict(self.diagnostics or {}))

    @property
    def stages(self):
        return len(self.inductances)

    @property
    def ports(self):
        return len(self.port_names)

    def truncate(self, stages):
        """Leading last-L network; original coefficients/port axes retained."""
        if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or not 1 <= stages <= self.stages:
            raise ValueError('Requested stage count is unavailable.')
        basis = None if self.magnetic_basis is None else self.magnetic_basis[:, :stages*self.ports]
        return MatrixLadder(self.resistances[:stages], self.inductances[:stages], self.port_names,
                             'last_inductor', self.initialization, basis, self.diagnostics)


def build_matrix_cln(operators, stages, *, initialization='voltage',
                     termination='last_inductor', retain_basis=True,
                     breakdown_tolerance=1e-12):
    """PM20 block recurrence; sparse FE solves, small full port-matrix solves.

    Partial block rank loss stops at the last complete stage and is reported;
    it is not regularized/deflated or mislabeled as exact field exhaustion.
    """
    if not isinstance(operators, MultiportOperators):
        raise TypeError('Expected MultiportOperators.')
    if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 1:
        raise ValueError('stages must be a positive integer.')
    if initialization not in ('voltage', 'current') or termination not in ('last_inductor', 'last_resistor'):
        raise ValueError('Unknown initialization/termination.')
    if not np.isfinite(breakdown_tolerance) or breakdown_tolerance <= 0:
        raise ValueError('breakdown_tolerance must be positive.')
    start = perf_counter()
    K, M, B, G = operators.K, operators.M, operators.B, operators.G
    p = len(operators.port_names)
    lu = splu(K.tocsc()); factored = perf_counter()
    Q, seed = operators.conductivity_factor, operators.source_factor
    identity = np.eye(p)
    inverse = lambda matrix: cho_solve(cho_factor(matrix), identity)
    right_solve = lambda value, matrix: cho_solve(cho_factor(matrix), value.T).T
    resistances, inductances, blocks, electric_blocks = [inverse(G)], [], [], []
    conductance_blocks = []
    Z = np.zeros_like(B); C = identity.copy(); previous = np.zeros_like(B)
    stop_reason, actual_tail = 'requested_order', termination
    solves = 0

    def gram(c, z):
        if Q is not None:
            value = seed@c+Q@z
            return value.T@value
        return c.T@G@c+c.T@(B.T@z)+z.T@(B@c)+z.T@(M@z)

    def rank_status(matrix, reference):
        # Csak a kicsi portblokk sajátértékeit nézzük; a teljes FEM-mátrix
        # nem sűrűsödik. Az első blokk skálája rögzíti a felbontási küszöböt.
        scale = np.sqrt(np.maximum(np.diag(reference), 1e-300))
        eigenvalues = np.linalg.eigvalsh(matrix/np.outer(scale, scale))
        if eigenvalues[0] < -breakdown_tolerance:
            raise ArithmeticError('Negative block norm beyond roundoff tolerance.')
        return np.count_nonzero(eigenvalues > breakdown_tolerance)

    for n in range(stages):
        # (5): az új mezőblokknak p külön gerjesztett oszlopa van. A kis
        # R-mátrix jobbról szoroz; a kölcsönös tagokat nem diagonalizáljuk.
        if n == 0:
            load = B@resistances[0]
        elif initialization == 'voltage':
            load = (B@C+M@Z)@resistances[-1]
        else:
            load = (M@Z-B@cho_solve(cho_factor(G), B.T@Z))@resistances[-1]
        A = previous+lu.solve(load); solves += p
        # A régi fokozatok blokkjait eltávolítjuk mágneses energiában;
        # egy fokozaton belül a fizikai portkoordináták változatlanok.
        for _ in range(2):
            for older, energy in zip(blocks, inductances):
                A -= older@cho_solve(cho_factor(energy), older.T@(K@A))
        L = A.T@(K@A); L = .5*(L+L.T)
        rank = rank_status(L, inductances[0] if inductances else L)
        if rank < p:
            if not inductances:
                raise ArithmeticError('Initial magnetic port block is rank deficient; choose independent ports.')
            stop_reason = 'magnetic_block_rank_loss' if rank else 'magnetic_block_exhaustion'
            actual_tail = 'last_resistor'
            break
        conductance_blocks.append(gram(C, Z))
        electric_blocks.append((C.copy(), Z.copy()))
        blocks.append(A.copy()); inductances.append(L)
        previous = A
        # (6): Faraday-lépés, ezúttal a TELJES L-blokk jobb oldali inverzével.
        Z = Z-right_solve(A, L)
        if initialization == 'current':
            C = -cho_solve(cho_factor(G), B.T@Z)
        next_g = gram(C, Z); next_g = .5*(next_g+next_g.T)
        rank = rank_status(next_g, G)
        if rank < p:
            stop_reason = 'electric_block_rank_loss' if rank else 'electric_block_exhaustion'
            actual_tail = 'last_inductor'
            break
        if n+1 < stages or termination == 'last_resistor':
            resistances.append(inverse(next_g))

    m = len(inductances)
    basis = np.column_stack(blocks)
    magnetic_gram = basis.T@(K@basis)
    energy_diagonal = block_diag(*inductances)
    if Q is not None:
        fields = np.column_stack([seed@c+Q@z for c, z in electric_blocks])
        electric_gram = fields.T@fields
    else:
        electric_gram = np.block([[ci.T@G@cj+ci.T@(B.T@zj)+zi.T@(B@cj)+zi.T@(M@zj)
                                   for cj, zj in electric_blocks] for ci, zi in electric_blocks])
    conductivity_diagonal = block_diag(*conductance_blocks)
    defect = lambda value, target: float(np.max(abs(value-target)/np.sqrt(np.outer(np.diag(target), np.diag(target)))))
    diagnostics = {'requested_stages': int(stages), 'actual_stages': m, 'ports': p,
                   'stop_reason': stop_reason, 'termination_requested': termination,
                   'K_right_hand_side_solves': solves, 'factorization_seconds': factored-start,
                   'offline_seconds': perf_counter()-start,
                   'magnetic_block_orthogonality_defect': defect(magnetic_gram, energy_diagonal),
                   'electric_block_orthogonality_defect': defect(electric_gram, conductivity_diagonal),
                   'basis_bytes': basis.nbytes if retain_basis else 0,
                   'sparse_operator_bytes': sum(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes for x in (K, M))}
    return MatrixLadder(np.asarray(resistances[:m+(actual_tail == 'last_resistor')]),
                         np.asarray(inductances), operators.port_names, actual_tail,
                         initialization, basis if retain_basis else None, diagnostics)


def _matrix_system(ladder, source_resistance):
    n, p = ladder.stages, ladder.ports
    source = np.asarray(source_resistance, dtype=float)
    if source.ndim == 0:
        source = float(source)*np.eye(p)
    if source.shape != (p, p) or not np.all(np.isfinite(source)) or not np.allclose(source, source.T) or np.linalg.eigvalsh(source)[0] < 0:
        raise ValueError('Source resistance must be a real symmetric PSD port matrix or nonnegative scalar.')
    r = ladder.resistances[:n].copy(); r[0] += source
    T = np.kron(np.triu(np.ones((n, n))), np.eye(p))
    S = np.tile(np.eye(p), (n, 1))
    resistance, inductance = block_diag(*r), block_diag(*ladder.inductances)
    H = T.T@resistance@T; B = S; D = np.zeros((p, p))
    if ladder.termination == 'last_resistor':
        h = T.T@resistance@S
        D = cho_solve(cho_factor(r.sum(axis=0)+ladder.resistances[-1]), np.eye(p))
        H = H-h@D@h.T
        B = B-h@D
    return H, inductance, B, D, source


def simulate_multiport_voltage(ladder, times, voltage, *, source_resistance=0., initial_currents=None):
    """Backward Euler for ordered physical voltage/current vectors [V,A,s]."""
    times = np.array(times, dtype=float, copy=True)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError('Times must be finite and strictly increasing.')
    values = np.asarray([voltage(t) for t in times] if callable(voltage) else voltage)
    if np.iscomplexobj(values) or values.shape != (len(times), ladder.ports) or not np.all(np.isfinite(values)):
        raise ValueError('Expected real voltage samples shaped (time, port).')
    H, L, B, D, source = _matrix_system(ladder, source_resistance)
    states = np.zeros((len(times), ladder.stages*ladder.ports))
    if initial_currents is not None:
        initial = np.asarray(initial_currents)
        if initial.shape != (ladder.stages, ladder.ports) or np.iscomplexobj(initial) or not np.all(np.isfinite(initial)):
            raise ValueError('Expected real initial currents shaped (stage, port).')
        states[0] = initial.ravel()
    cache = {}
    for k, dt in enumerate(np.diff(times), 1):
        if dt not in cache:
            cache[dt] = cho_factor(H+L/dt)
        states[k] = cho_solve(cache[dt], B@values[k]+L@states[k-1]/dt)
    current = states@B+values@D.T
    quadratic = lambda x, matrix: np.einsum('ni,ij,nj->n', x, matrix, x)
    energy = .5*quadratic(states, L)
    dissipated = quadratic(states, H)+quadratic(values, D)
    source_loss = quadratic(current, source)
    numerical = np.zeros(len(times))
    numerical[1:] = .5*quadratic(np.diff(states, axis=0), L)/np.diff(times)
    residual = np.zeros(len(times))
    residual[1:] = np.sum(values[1:]*current[1:], axis=1)-np.diff(energy)/np.diff(times)-dissipated[1:]-numerical[1:]
    return VoltageTrace(times, values.copy(), values-current@source.T, current,
                         states.reshape(len(times), ladder.stages, ladder.ports),
                         energy, dissipated-source_loss, source_loss, numerical, residual)


def multiport_admittance(ladder, frequencies, *, source_resistance=0.):
    """Full ordered Y(f) [S], peak phasors exp(+j*omega*t)."""
    f = np.asarray(frequencies, dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ValueError('Expected finite nonnegative frequencies.')
    H, L, B, D, _ = _matrix_system(ladder, source_resistance)
    values = [B.T@np.linalg.solve(H+2j*np.pi*freq*L, B)+D for freq in f.ravel()]
    return np.asarray(values).reshape(f.shape+(ladder.ports, ladder.ports))
