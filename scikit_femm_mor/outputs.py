"""Field reconstruction, reduced quadratic outputs and linear Joule losses.

Magnetic reconstruction follows P18 (20)/PM20 (11); force reduction follows
Shindo et al., IEEJ JIA 7(4), 305--313 (2018), (58)--(60).
Native FEM evaluators supply the actual stress/integration definitions.
"""
from dataclasses import dataclass
import numpy as np


def _owned(value):
    result = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError('Output coefficients must be finite.')
    result.setflags(write=False)
    return result








def _shape(model):
    ladder = model.ladder
    return ((ladder.stages, ladder.ports) if hasattr(ladder, 'ports')
            else (ladder.stages,))


def _states(values, shape):
    values = np.asarray(values)
    if values.ndim < len(shape) or values.shape[-len(shape):] != tuple(shape):
        raise ValueError(f'Expected trailing branch-state shape {tuple(shape)}.')
    if not np.all(np.isfinite(values)):
        raise ValueError('Branch states must be finite.')
    return values.reshape(values.shape[:-len(shape)]+(int(np.prod(shape)),))


def _basis(model):
    basis = model.ladder.magnetic_basis
    if basis is None:
        raise ValueError('Field outputs require retain_basis=True during reduction.')
    if basis.shape != (model.operators.K.shape[0], int(np.prod(_shape(model)))):
        raise ValueError('Reconstruction basis and operator dimensions disagree.')
    return basis


def reconstruct_potential(model, branch_currents, *, full=True):
    """Return A_z coefficients [Wb/m], preserving leading batch dimensions.

    Full output lifts the owned free-DOF basis with zero Dirichlet values.
    No caller field arrays or solver runtime objects are changed.
    """
    # A fokozatonkénti ágáramokat a megtartott térbeli módusokkal összegezzük.
    free = _states(branch_currents, _shape(model))@_basis(model).T
    if not full:
        return free
    result = np.zeros(free.shape[:-1]+(model.operators.full_dof_count,), dtype=free.dtype)
    result[..., model.operators.free_dofs] = free
    return result


@dataclass(frozen=True)
class QuadraticOutput:
    """Small real symmetric forms; final result axis follows ``names``.

    Instantaneous/dc: x.T C x, real states only. Peak/rms: real(x.H C x)
    times 1/2 or 1. Units are those of the supplied native evaluator.
    """
    coefficients: np.ndarray
    state_shape: tuple
    names: tuple

    def __post_init__(self):
        if np.iscomplexobj(self.coefficients):
            raise ValueError('Fixed linear output forms must be real.')
        coefficients = _owned(self.coefficients)
        shape, names = tuple(self.state_shape), tuple(self.names)
        if not shape or any(not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
            raise ValueError('State dimensions must be positive integers.')
        n = int(np.prod(shape))
        if not names or len(set(names)) != len(names) or coefficients.shape != (len(names), n, n):
            raise ValueError('Output names and coefficient dimensions disagree.')
        if not np.allclose(coefficients, coefficients.swapaxes(-1, -2), rtol=1e-12, atol=0.):
            raise ValueError('Output forms must be symmetric.')
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, 'state_shape', shape)
        object.__setattr__(self, 'names', names)

    def evaluate(self, branch_currents, *, convention='instantaneous'):
        """Evaluate arbitrary batches without reconstructing any FE field."""
        x = _states(branch_currents, self.state_shape)
        if convention in ('instantaneous', 'dc'):
            if np.iscomplexobj(x) and np.any(x.imag != 0):
                raise ValueError('Instantaneous states must be real.')
            factor = 1.
        elif convention in ('peak', 'rms'):
            factor = .5 if convention == 'peak' else 1.
        else:
            raise ValueError('Use instantaneous, dc, peak or rms convention.')
        return factor*np.einsum('...i,oij,...j->...o', x.conj(), self.coefficients, x).real


def reduce_quadratic_output(model, evaluator, *, names):
    """Reduce a homogeneous quadratic native evaluator by polarization.

    ``evaluator(full_A)`` returns a real vector in the declared name order.
    Geometry, integration contour/domain and material law must remain fixed.
    Offline cost: 1+r(r+1)/2 native calls plus a consistency probe; no dense
    full-order square operator is formed. Online cost is O(outputs*r**2).
    """
    basis = _basis(model)
    names = tuple(names)
    r = basis.shape[1]
    lifted = np.zeros((model.operators.full_dof_count, r))
    lifted[model.operators.free_dofs] = basis

    def sample(a):
        value = np.asarray(evaluator(a))
        if value.shape != (len(names),) or np.iscomplexobj(value) or not np.all(np.isfinite(value)):
            raise ValueError('Native output must be a finite real vector matching names.')
        return value

    if np.any(sample(np.zeros(lifted.shape[0])) != 0):
        raise ValueError('A homogeneous quadratic evaluator must vanish at zero.')
    coefficients = np.zeros((len(names), r, r))
    # Az egyedi bázisok a diagonált, a páronkénti összegek a kereszttagokat adják.
    for j in range(r):
        coefficients[:, j, j] = sample(lifted[:, j])
    for j in range(r):
        for k in range(j):
            cross = .5*(sample(lifted[:, j]+lifted[:, k])
                         -coefficients[:, j, j]-coefficients[:, k, k])
            coefficients[:, j, k] = coefficients[:, k, j] = cross
    result = QuadraticOutput(coefficients, _shape(model), names)
    probe = np.cos(np.arange(r)+.37)
    actual = sample(lifted@probe)
    expected = result.evaluate(probe.reshape(_shape(model)))
    scale = np.einsum('oij,i,j->o', abs(coefficients), abs(probe), abs(probe))
    if np.any(abs(actual-expected) > 1e-10*np.maximum(scale, np.finfo(float).tiny)):
        raise ValueError('Native evaluator failed the homogeneous quadratic consistency probe.')
    return result


def magnetic_energy_output(model):
    """Stored linear magnetic energy [J]; peak convention returns cycle mean."""
    basis = _basis(model)
    coefficients = .5*(basis.T@(model.operators.K@basis))
    coefficients = .5*(coefficients+coefficients.T)
    return QuadraticOutput(coefficients[None], _shape(model), ('magnetic_energy_J',))


@dataclass(frozen=True)
class JouleTrace:
    """Positive-time instantaneous conduction losses [W], no hysteresis."""
    times: np.ndarray
    by_material: dict
    total: np.ndarray


@dataclass(frozen=True)
class JouleLossModel:
    """Small forms in [branch derivative, physical port voltage]."""
    forms: QuadraticOutput
    branch_shape: tuple
    ports: int

    def evaluate(self, branch_derivative, voltage, *, convention='instantaneous'):
        """Return per-material loss, with final axis following forms.names.

        Harmonic use requires branch_derivative=j*omega*branch_phasor and
        matching peak/RMS voltage phasors. External source resistor excluded.
        """
        derivative = _states(branch_derivative, self.branch_shape)
        v = np.asarray(voltage)
        if self.ports == 1 and v.shape == derivative.shape[:-1]:
            v = v[..., None]
        if v.shape != derivative.shape[:-1]+(self.ports,):
            raise ValueError('Physical port voltage and derivative batch shapes disagree.')
        return self.forms.evaluate(np.concatenate((derivative, v), axis=-1), convention=convention)

    def evaluate_trace(self, trace):
        """Apply the same right-endpoint backward-Euler derivative as solver."""
        times = np.asarray(trace.times)
        dt = np.diff(times)
        if times.ndim != 1 or len(times) < 2 or np.any(~np.isfinite(times)) or np.any(dt <= 0):
            raise ValueError('Trace times must be finite and strictly increasing.')
        x = np.asarray(trace.branch_currents)
        derivative = np.diff(x, axis=0)/dt.reshape((-1,)+(1,)*len(self.branch_shape))
        values = self.evaluate(derivative, np.asarray(trace.voltage)[1:])
        return JouleTrace(times[1:].copy(), {name: values[:, j].copy() for j, name in enumerate(self.forms.names)}, values.sum(axis=-1))


def joule_loss_model(model):
    """Precompute physical E=-dA/dt-gradV loss, grouped by native material.

    For last-L tails this Faraday-admissible field generally has a truncation
    contribution beyond the circuit's Joule power; do not force equality.
    Without quadrature row metadata only an aggregate conductor loss is given.
    """
    basis, op = _basis(model), model.operators
    scalar = not hasattr(op, 'B')
    ports = 1 if scalar else len(op.port_names)
    Q = op.conductivity_factor
    groups = op.metadata.get('conductivity_rows')
    if Q is not None:
        source = op.source_factor[:, None] if scalar else op.source_factor
        D = Q@basis
        if groups is None:
            groups = {'all_conductors': (0, Q.shape[0])}
        coverage = np.concatenate([np.arange(*interval) for interval in groups.values()]) if groups else np.empty(0, dtype=int)
        if not np.array_equal(np.sort(coverage), np.arange(Q.shape[0])):
            raise ValueError('Conductivity material rows must partition the quadrature factor.')
        matrices = []
        # Anyagonként a súlyozott E-mező Gram-mátrixa lesz a kis veszteségoperátor.
        for start, stop in groups.values():
            electric = np.column_stack((D[start:stop], -source[start:stop]))
            matrices.append(electric.T@electric)
        names = tuple(groups)
    else:
        B = op.q[:, None] if scalar else op.B
        G = np.array([[op.g]]) if scalar else op.G
        coupling = basis.T@B
        matrices = [np.block([[basis.T@(op.M@basis), -coupling], [-coupling.T, G]])]
        names = ('all_conductors',)
    matrices = np.asarray(matrices)
    matrices = .5*(matrices+matrices.swapaxes(-1, -2))
    return JouleLossModel(QuadraticOutput(matrices, (basis.shape[1]+ports,), names), _shape(model), ports)
