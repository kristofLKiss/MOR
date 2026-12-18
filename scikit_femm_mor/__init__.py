"""Linear and frozen-material Cauer ladder reduction and physical outputs."""
from importlib import import_module

__version__ = "0.4.0.dev0"

_EXPORTS = {'ScalarOperators': ('fem_adapter', 'ScalarOperators'),
 'from_scikit_femm': ('fem_adapter', 'from_scikit_femm'),
 'from_scikit_femm_multiport': ('fem_adapter', 'from_scikit_femm_multiport'),
 'uniform_conductor_resistance': ('fem_adapter', 'uniform_conductor_resistance'),
 'MultiportOperators': ('multiport', 'MultiportOperators'),
 'MatrixLadder': ('multiport', 'MatrixLadder'),
 'build_matrix_cln': ('multiport', 'build_matrix_cln'),
 'simulate_multiport_voltage': ('multiport', 'simulate_multiport_voltage'),
 'multiport_admittance': ('multiport', 'multiport_admittance'),
 'VoltageTrace': ('simulation', 'VoltageTrace'),
 'simulate_voltage': ('simulation', 'simulate_voltage'),
 'admittance': ('simulation', 'admittance'),
 'HarmonicErrorEstimate': ('error', 'HarmonicErrorEstimate'),
 'estimate_harmonic_error': ('error', 'estimate_harmonic_error'),
 'TransientErrorEstimate': ('error', 'TransientErrorEstimate'),
 'estimate_transient_error': ('error', 'estimate_transient_error'),
 'QuadraticOutput': ('outputs', 'QuadraticOutput'),
 'JouleLossModel': ('outputs', 'JouleLossModel'),
 'JouleTrace': ('outputs', 'JouleTrace'),
 'reconstruct_potential': ('outputs', 'reconstruct_potential'),
 'reduce_quadratic_output': ('outputs', 'reduce_quadratic_output'),
 'magnetic_energy_output': ('outputs', 'magnetic_energy_output'),
 'joule_loss_model': ('outputs', 'joule_loss_model'),
 'from_scikit_femm_bias': ('fem_adapter', 'from_scikit_femm_bias'),
 'CurrentPortOperators': ('magnetic_ports', 'CurrentPortOperators'),
 'CurrentPortTrace': ('magnetic_ports', 'CurrentPortTrace'),
 'CurrentCLNModel': ('magnetic_ports', 'CurrentCLNModel'),
 'build_current_cln': ('magnetic_ports', 'build_current_cln'),
 'assemble_neumann_ports': ('magnetic_ports', 'assemble_neumann_ports'),
 'from_scikit_femm_current': ('magnetic_ports', 'from_scikit_femm_current'),
 'from_scikit_femm_axisymmetric_current': ('magnetic_ports',
                                           'from_scikit_femm_axisymmetric_current'),
 'ScalarLadder': ('cln', 'ScalarLadder'),
 'build_scalar_cln': ('cln', 'build_scalar_cln'),
 'CLNModel': ('cln', 'CLNModel'),
 'ShiftedCLNDescriptor': ('shifted_cln', 'ShiftedCLNDescriptor'),
 'build_shifted_cln': ('shifted_cln', 'build_shifted_cln'),
 'SampledFrontCoverage': ('front_reuse', 'SampledFrontCoverage'),
 'MeshAwareCosts': ('hybrid_policy', 'MeshAwareCosts')}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load the owning module on demand and preserve the canonical CLN copy."""
    if name not in _EXPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module, attribute = _EXPORTS[name]
    source = import_module(module) if module == 'cln' else import_module('.'+module, __name__)
    value = getattr(source, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
