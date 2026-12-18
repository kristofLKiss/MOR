"""Runnable code-only examples.

Install the compatible scikit-femm dependency, then from this checkout:

    python -m pip install ".[test]"
    python -B -m pytest -q
    python -B -m examples.voltage_driven_fem
    python -B -m examples.multiport_current
    python -B -m examples.shifted_frequency

TEAM36 uses the native scikit-femm examples/team36/team36.py coordinator.
It requires its adaptive mesh, state restoration and conservative-transfer
interfaces; the dependency version number alone does not identify this API.
Pass the compatible source explicitly as --fem-example. Input data and
computed outputs are not distributed. Generate a short native run first:

    python -B -m examples.team36_hybrid_250 --mode native --end 0.2
        --fem-example /path/to/team36.py --output results/native_bootstrap
    python -B -m examples.team36_calibration
        --fem-example /path/to/team36.py --reference results/native_bootstrap
    python -B -m examples.team36_hybrid_250 --mode hybrid
        --fem-example /path/to/team36.py
        --cost-calibration results/team36_calibration/report.json
        --output results/cln
    python -B -m examples.team36_hybrid_250 --mode cache
        --fem-example /path/to/team36.py --output results/cache
    python -B -m examples.team36_frequency_anchor_interpolation
        --fem-example /path/to/team36.py --reference results/cln

Join wrapped commands onto one line in the shell. Full transients can take
hours. --stop-after-time allows a short check with the complete forecast
schedule; --resume continues that same configuration. Timing-based decisions
depend on the machine and calibration; identical anchor schedules are not
promised. TEAM36 drivers use both public solver APIs and the supplied native
example's internal checkpoint/mesh helpers. No dependency source is patched.

The companion team36_cln_construction.tex contains the CLN construction
appendix as a manuscript fragment; its citations and main-text references
are resolved by the containing manuscript.
"""
