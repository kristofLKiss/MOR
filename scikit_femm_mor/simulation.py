"""Passive, geometry-independent simulation of scalar R/L Cauer networks."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _system(ladder, source_resistance):
    if not np.isfinite(source_resistance) or source_resistance < 0:
        raise ValueError("Source resistance must be finite and nonnegative.")
    n = ladder.stages
    r = ladder.resistances[:n].copy(); r[0] += source_resistance
    T = np.triu(np.ones((n, n)))
    H = T.T@(r[:, None]*T)
    b = np.ones(n); d = 0.
    if ladder.termination == 'last_resistor':
        h = T.T@r
        d = 1/(r.sum()+ladder.resistances[-1])
        H = H-d*np.outer(h, h)
        b = b-d*h
    return H, b, d


@dataclass(frozen=True)
class VoltageTrace:
    times: np.ndarray
    source_voltage: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    branch_currents: np.ndarray
    magnetic_energy: np.ndarray
    joule_power: np.ndarray
    source_resistor_power: np.ndarray
    numerical_dissipation: np.ndarray
    power_balance_residual: np.ndarray


def simulate_voltage(ladder, times, voltage, *, source_resistance=0., initial_currents=None):
    """Right-endpoint backward Euler; volts, amperes, seconds, joules, watts.

    Initial branch states default to zero; sample zero is the specified initial
    state, with last-R algebraic feedthrough. Ideal step comparisons use t>0.
    """
    times = np.array(times, dtype=float, copy=True)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be finite and strictly increasing.")
    values = np.array([voltage(t) for t in times] if callable(voltage) else voltage, dtype=float)
    if values.shape != times.shape or not np.all(np.isfinite(values)):
        raise ValueError("Supply one real finite voltage per time sample.")
    H, b, direct = _system(ladder, source_resistance)
    states = np.zeros((len(times), ladder.stages))
    if initial_currents is not None:
        initial = np.asarray(initial_currents, dtype=float)
        if initial.shape != (ladder.stages,) or not np.all(np.isfinite(initial)):
            raise ValueError("Invalid initial inductor currents.")
        states[0] = initial
    cache = {}
    for k, dt in enumerate(np.diff(times), 1):
        if dt not in cache:
            cache[dt] = cho_factor(H+np.diag(ladder.inductances/dt))
        states[k] = cho_solve(cache[dt], b*values[k]+ladder.inductances*states[k-1]/dt)
    current = states@b+direct*values
    energy = .5*(states**2)@ladder.inductances
    dissipated = np.einsum('ni,ij,nj->n', states, H, states)+direct*values**2
    source_loss = source_resistance*current**2
    port_voltage = values-source_resistance*current
    numerical = np.zeros(len(times))
    numerical[1:] = .5*(np.diff(states, axis=0)**2@ladder.inductances)/np.diff(times)
    residual = np.zeros(len(times))
    residual[1:] = values[1:]*current[1:]-np.diff(energy)/np.diff(times)-dissipated[1:]-numerical[1:]
    return VoltageTrace(times, values, port_voltage, current, states, energy, dissipated-source_loss,
                        source_loss, numerical, residual)


def admittance(ladder, frequencies, *, source_resistance=0.):
    """Complex input admittance [S], peak phasors exp(+j omega t)."""
    f = np.asarray(frequencies, dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f < 0):
        raise ValueError("Frequencies must be finite and nonnegative.")
    H, b, direct = _system(ladder, source_resistance)
    values = [b@np.linalg.solve(H+2j*np.pi*freq*np.diag(ladder.inductances), b)+direct for freq in f.ravel()]
    return np.asarray(values).reshape(f.shape)
