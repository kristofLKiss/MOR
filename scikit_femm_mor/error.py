"""Conditional harmonic and averaged transient CLN field-error bounds.

Equations (7),(8),(13),(14), DOI 10.1109/TMAG.2022.3165943.
Hiruma et al. (2022) harmonic (7),(8),(13),(14); Tobita et al. (2024)
time-domain/multiport (6),(11),(12),(14), DOI 10.1109/TMAG.2024.3466808.
Requires an actual field CLN with real static coefficients and admissible
paired fields/boundaries. No terminal-current or pointwise-in-time bound is claimed.
"""
from dataclasses import dataclass
import numpy as np
from .simulation import _system


@dataclass(frozen=True)
class TransientErrorEstimate:
    """2024 last-L electric-field estimator, zero magnetic initial states.

    Indicator/average arrays refer to positive-time BE samples. The trace
    includes its initial sample. Only the accumulated/time-averaged squared
    field norm is bounded; the instantaneous indicator may underestimate.
    """
    trace: object
    times: np.ndarray
    tail_voltage: np.ndarray
    instantaneous_indicator_squared: np.ndarray
    integrated_squared_bound: np.ndarray
    time_average_squared_bound: np.ndarray

    @property
    def rms_error_bound(self):
        """Square root of the time-averaged squared electric norm [sqrt(W)]."""
        return np.sqrt(self.time_average_squared_bound)


def estimate_transient_error(ladder, times, voltage, *, stages, source_resistance=0.):
    """Tobita et al. 2024 (6),(11),(12),(14), scalar or full matrix CLN.

    Run a shorter last-L model, with zero initial inductor currents. The
    parent must supply its next R block. A bound against BE FEM requires the
    same voltage/time grid and zero initial magnetic field; nonlinear and
    spatial-discretization error are not covered. No pointwise bound is given.
    """
    from cln import ScalarLadder
    from .multiport import MatrixLadder, simulate_multiport_voltage
    from .simulation import simulate_voltage
    if not isinstance(ladder, (ScalarLadder, MatrixLadder)):
        raise TypeError('Expected a scalar or matrix field CLN ladder.')
    short = ladder.truncate(stages)
    if len(ladder.resistances) <= stages:
        raise ValueError('Transient estimation requires the next resistance; build more stages.')
    # A rövidebb last-L hálózatot futtatjuk; a következő R csak a
    # komplementer villamos mező normáját adja. Kezdeti ágáramok mindig nullák.
    matrix = isinstance(short, MatrixLadder)
    simulator = simulate_multiport_voltage if matrix else simulate_voltage
    trace = simulator(short, times, voltage, source_resistance=source_resistance)
    dt = np.diff(trace.times)
    if matrix:
        derivative = np.diff(trace.branch_currents[:, -1, :], axis=0)/dt[:, None]
        tail_voltage = derivative@short.inductances[-1].T
        # Teljes portmátrix: a kölcsönös ellenállástagok is hozzájárulnak.
        weighted = np.linalg.solve(ladder.resistances[stages], tail_voltage.T).T
        indicator = np.sum(tail_voltage*weighted, axis=1)
    else:
        derivative = np.diff(trace.branch_currents[:, -1])/dt
        tail_voltage = short.inductances[-1]*derivative
        indicator = tail_voltage**2/ladder.resistances[stages]
    # Ugyanaz a jobb végpontos BE-szabály integrál, mint a mezőreferenciában.
    # Az időátlag ad korlátot; az egyes minták indikátora önmagában nem.
    accumulated = np.cumsum(dt*indicator)
    average = accumulated/(trace.times[1:]-trace.times[0])
    return TransientErrorEstimate(trace, trace.times[1:].copy(), tail_voltage,
                                   indicator, accumulated, average)


@dataclass(frozen=True)
class HarmonicErrorEstimate:
    """Peak-phasor norm bound and the truncated network's branch solution.

    magnetic: squared norms in J; electric: squared norms in W, using the
    physical integration domain. These are not cycle-average energy/power.
    The API does not independently certify admissibility of supplied ladders.
    """
    frequencies: np.ndarray
    stages: int
    termination: str
    norm: str
    source_voltage: np.ndarray
    current: np.ndarray
    branch_currents: np.ndarray
    resistor_voltages: np.ndarray
    correction_amplitude: np.ndarray
    squared_error_bound: np.ndarray
    reduced_norm_squared: np.ndarray
    norm_lower: np.ndarray
    norm_upper: np.ndarray

    @property
    def error_bound(self):
        """Unsquared norm bound: sqrt(J) or sqrt(W), respectively."""
        return np.sqrt(self.squared_error_bound)


def estimate_harmonic_error(ladder, frequencies, *, stages,
                            termination='last_inductor', voltage=1.,
                            source_resistance=0.):
    """Evaluate the published estimator with one extra known CLN coefficient.

    `ladder` must contain enough stages to supply the next L (last-R) or R
    (last-L). Only the requested truncated circuit is solved. Voltage is a
    scalar or frequency-shaped complex peak phasor. Frequencies must be >0.
    `stages` always counts dynamic inductors, including for last-L circuits;
    the paper's (8) labels a stages=N+1 network using N.
    """
    from cln import ScalarLadder
    if not isinstance(ladder, ScalarLadder):
        raise TypeError('Expected a scalar field CLN ladder.')
    if isinstance(stages, bool) or not isinstance(stages, (int, np.integer)) or stages < 1:
        raise ValueError('stages must be a positive integer.')
    if termination not in ('last_inductor', 'last_resistor'):
        raise ValueError('Unknown termination.')
    f = np.array(frequencies, dtype=float, copy=True)
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError('The harmonic estimator requires positive finite frequencies.')
    values = np.broadcast_to(np.asarray(voltage, dtype=complex), f.shape).copy()
    if not np.all(np.isfinite(values)):
        raise ValueError('Voltage phasors must be finite.')
    if termination == 'last_resistor' and stages >= ladder.stages:
        raise ValueError('Magnetic estimation requires the next inductance; build more CLN stages.')
    if stages > ladder.stages or len(ladder.resistances) <= stages:
        raise ValueError('Estimation requires the next resistance; build more CLN stages.')

    # A publikáció szerinti CSONKOLT hálózatot oldjuk meg. A következő
    # együttható csak a komplementer mező normájához kell, nem új állapot.
    truncated = ScalarLadder(ladder.resistances[:stages+(termination == 'last_resistor')],
                             ladder.inductances[:stages], termination,
                             ladder.initialization)
    H, b, direct = _system(truncated, source_resistance)
    currents, branches, drops, corrections = [], [], [], []
    T = np.triu(np.ones((stages, stages)))
    series_r = truncated.resistances[:stages].copy()
    series_r[0] += source_resistance
    h = T.T@series_r
    for freq, v in zip(f.ravel(), values.ravel()):
        s = 2j*np.pi*freq
        state = np.linalg.solve(H+s*np.diag(truncated.inductances), b*v)
        # Last-R esetén a lezáró ellenállás algebrai árama minden soros
        # ellenálláson átfolyik az induktoráramok megfelelő összege mellett.
        tail = direct*(v-h@state) if termination == 'last_resistor' else 0j
        resistor_v = truncated.resistances[:stages]*(T@state+tail)
        if termination == 'last_resistor':
            resistor_v = np.append(resistor_v, truncated.resistances[-1]*tail)
            correction = tail                         # i_(2N+1), (7)
        else:
            correction = s*truncated.inductances[-1]*state[-1]  # v_(2N+2), (8)
        currents.append(b@state+direct*v)
        branches.append(state)
        drops.append(resistor_v)
        corrections.append(correction)
    branch = np.asarray(branches).reshape(f.shape+(stages,))
    resistor_v = np.asarray(drops).reshape(f.shape+(len(truncated.resistances),))
    correction = np.asarray(corrections).reshape(f.shape)

    # (7): a mágneses korrekció normája L_next*|i_tail|².
    # (8): a villamos korrekció normája |v_tail|²/R_next.
    if termination == 'last_resistor':
        norm = 'magnetic'
        squared = ladder.inductances[stages]*abs(correction)**2
        reduced = np.sum(truncated.inductances*abs(branch)**2, axis=-1)
    else:
        norm = 'electric'
        squared = abs(correction)**2/ladder.resistances[stages]
        reduced = np.sum(abs(resistor_v)**2/truncated.resistances, axis=-1)

    # (13),(14): a komplementer mezőpár felezőpontja körüli normaintervallum.
    # Az alsó végpontot a racionalizált, algebrailag azonos képlettel írjuk,
    # hogy d-epsilon/2 kivonási kerekítése ne veszítsen pontosságot.
    half = .5*np.sqrt(squared)
    center = np.sqrt(reduced+half**2)
    upper = center+half
    lower = np.divide(reduced, upper, out=np.zeros_like(reduced), where=upper > 0)
    return HarmonicErrorEstimate(f, int(stages), termination, norm, values,
                                 np.asarray(currents).reshape(f.shape), branch,
                                 resistor_v, correction, squared, reduced,
                                 lower, upper)
