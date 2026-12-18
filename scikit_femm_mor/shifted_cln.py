"""Experimental PX19 two-expansion current-port CLN field construction.

Kuriyama et al., TMAG 2019, doi:10.1109/TMAG.2019.2900766, (6)--(16).
The output is a physical K/M descriptor in the generated CLN field space.
It is NOT represented by ordinary unshifted R/L coefficients: the published
shifted circuit has additional elements and couplings. Single real port only.

The matching Fig. 3 circuit retains the last resistor link and its shifted
parallel inductor. The conditioned coordinates below are not the raw
physical inductor branch currents.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu
from .magnetic_ports import CurrentPortOperators


@dataclass
class ShiftedCLNDescriptor:
    basis: np.ndarray
    K: np.ndarray
    M: np.ndarray
    B: np.ndarray
    diagnostics: dict

    def response(self, frequency, current=1., order=None):
        n = self.K.shape[0] if order is None else order
        s = 2j*np.pi*frequency
        x = np.linalg.solve(self.K[:n, :n]+s*self.M[:n, :n], self.B[:n]*current)
        z = s*np.vdot(self.B[:n], x)/current
        power = float(abs(s)**2*np.vdot(x, self.M[:n, :n]@x).real)
        return z, power, self.basis[:, :n]@x


def build_shifted_cln(op, stages, *, shift_hz=1000., first_stages=2):
    """Execute the PX19 raw recurrence, then condition its physical field span.

    Start at zero expansion. Switch after ``first_stages`` magnetic modes;
    the first shifted raw mode and its corrected reconstruction mode differ
    according to (14). Continue the recurrence with the RAW mode as specified
    in Fig.1/Step 3. No harmonic FEM snapshots or fitted poles are used.
    """
    if not isinstance(op, CurrentPortOperators) or op.B.shape[1] != 1:
        raise ValueError('One constrained real impressed-current port required.')
    if stages < 1 or not 1 <= first_stages <= stages or shift_hz < 0:
        raise ValueError('Invalid expansion schedule.')
    start = perf_counter()
    K, M, b = op.K, op.M, op.B[:, 0]
    lu = splu(K.tocsc())
    factor_seconds = perf_counter()-start
    raw = lu.solve(b)
    electric = np.zeros_like(raw)
    raw_modes, lambdas, basis = [], [], []
    shifted = K
    solve_count = 1
    history = []
    for n in range(stages):
        switching = n == first_stages and shift_hz > 0
        if n:
            resistance = 1./float(electric@(M@electric))
            if switching:
                shifted = K+2*np.pi*shift_hz*M
                tick = perf_counter()
                lu = splu(shifted.tocsc())
                factor_seconds += perf_counter()-tick
                raw = lu.solve(K@raw+M@electric*resistance)  # PX19 (9)
            else:
                raw = raw+lu.solve(M@electric*resistance)  # Fig.1
            solve_count += 1
        lam = float(raw@(shifted@raw))
        if not np.isfinite(lam) or lam <= 0:
            break
        reconstruction = raw.copy()
        if switching:
            # PX19 (13)--(14); every earlier mode uses the original K0.
            for old, ell in zip(raw_modes, lambdas):
                reconstruction -= old*float(raw@(K@old))/ell
        electric -= reconstruction/lam
        raw_modes.append(raw.copy())
        lambdas.append(lam)
        # Invertible triangular change of generated field coordinates only.
        # Physical projection is evaluated in this stable K-orthonormal span.
        q = reconstruction.copy()
        initial = float(q@(K@q))
        for _ in range(2):
            for old in basis:
                q -= old*float(old@(K@q))
        norm = float(q@(K@q))
        if not np.isfinite(norm) or norm <= max(initial, 1e-300)*1e-24:
            break
        basis.append(q/np.sqrt(norm))
        history.append(perf_counter()-start)
    U = np.column_stack(basis)
    Kr, Mr = U.T@(K@U), U.T@(M@U)
    return ShiftedCLNDescriptor(U, .5*(Kr+Kr.T), .5*(Mr+Mr.T), U.T@b,
        dict(source='PX19 (6),(9)-(16), current initialization',
             representation='physical descriptor of shifted-CLN fields; not ordinary R/L ladder',
             requested_stages=stages, stages=U.shape[1], first_stages=first_stages,
             real_shift_rad_s=2*np.pi*shift_hz, factorization_seconds=factor_seconds,
             factorizations=1+int(stages>first_stages and shift_hz>0),
             linear_solves=solve_count, prefix_seconds=history,
             build_seconds=perf_counter()-start,
             K_orthogonality_defect=float(np.max(abs(Kr-np.eye(len(Kr)))))))
