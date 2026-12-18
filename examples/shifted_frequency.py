"""Two-expansion CLN compared with an independently stamped generalized circuit.

Uses a deterministic algebraic diffusion model, not a geometrical benchmark.
The circuit equations follow Kuriyama et al., DOI 10.1109/TMAG.2019.2900766.
Run from the checkout: python -B -m examples.shifted_frequency
"""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scikit_femm_mor import CurrentPortOperators, build_shifted_cln
from examples.reference_shifted_circuit import build_published_circuit


def main():
    rng = np.random.default_rng(116)
    q, _ = np.linalg.qr(rng.normal(size=(18, 18)))
    K = csr_matrix(q@np.diag(np.geomspace(1, 15, 18))@q.T)
    M = diags(np.r_[0., 0., np.geomspace(1e-5, 1, 16)])
    op = CurrentPortOperators(K, M, rng.normal(size=(18, 1)), ('current',))
    model = build_shifted_cln(op, 6, shift_hz=300, first_stages=2)
    circuit = build_published_circuit(op, 6, shift_hz=300, first_stages=2)
    errors = []
    for frequency in np.geomspace(.1, 2e4, 19):
        z, power, field = model.response(frequency, current=3.)
        zc, pc, ac, _ = circuit.response(frequency, current=3.)
        np.testing.assert_allclose(zc, z, rtol=2e-8, atol=1e-10)
        np.testing.assert_allclose(pc, power, rtol=2e-8, atol=1e-10)
        errors.append(np.linalg.norm(ac-field)/np.linalg.norm(field))
    print(f'Maximum circuit/descriptor field difference: {max(errors):.3e}')


if __name__ == '__main__':
    main()
