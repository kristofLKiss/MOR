"""Two-port linear CLN example with an independent backward-Euler reference.

This deterministic algebraic example exercises mutual coupling, current-driven
field recovery and impedance. It is not a geometrical or published FEM benchmark.
Run from the checkout: python -B -m examples.multiport_current
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scikit_femm_mor import CLNModel, CurrentPortOperators


def main():
    K = diags([1., 2., 4., 8.]).tocsr()
    M = diags([.2, .4, .3, .7]).tocsr()
    B = np.array([[1., .2], [.3, 1.], [.2, -.5], [.7, .3]])
    model = CLNModel.from_current_operators(CurrentPortOperators(K, M, B, ('a', 'b')), 2)
    times = np.linspace(0., 1., 101)
    currents = np.column_stack((np.sin(3*times), .2*np.sin(7*times)))
    trace = model.simulate_current(times, currents)
    full = np.zeros((len(times), 4))
    for k, dt in enumerate(np.diff(times), 1):
        full[k] = spsolve(K+M/dt, B@currents[k]+M@full[k-1]/dt)
    recovered = model.reconstruct_potential(trace.branch_currents)
    error = np.linalg.norm(recovered-full)/np.linalg.norm(full)
    np.testing.assert_allclose(recovered, full, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(trace.power_balance_residual, 0., atol=1e-12)
    print(f'Two ports, {model.stages} stages; relative field error: {error:.3e}')


if __name__ == '__main__':
    main()
