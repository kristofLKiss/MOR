"""Measure CLN preparation/evaluation costs from a locally generated TEAM36 state.

Run team36_hybrid_250.py in native mode first (a short run is sufficient).
Then pass its output directory as --reference. The generated report is the
--cost-calibration input for hybrid mode; it contains timings, not training data.
Calibration is a separate preprocessing cost and is not included in the later
hybrid production timer. No future temperatures or fields enter the forecast.
"""
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from . import team36_support as common
else:
    import team36_support as common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fem-example', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--time', type=float, default=0.)
    parser.add_argument('--output', type=Path,
                        default=common.ROOT/'results/team36_calibration')
    args = parser.parse_args()
    common.configure(args.fem_example)
    out = common.output_directory(args.output)
    base, source = common.native()
    reference = args.reference.resolve()
    rows = json.loads((reference/'ledger.json').read_text())['rows']
    matches = [r for r in rows if np.isclose(r['time_s'], args.time, rtol=0, atol=1e-10)]
    if len(matches) != 1:
        raise ValueError('The reference must contain exactly one requested state')
    step = matches[0]['step']
    setup, _, field = common.restore(base, reference, step, out/'restore')
    op, assembly = common.timed(lambda: common.frozen_operator(setup, field))
    model, build = common.timed(lambda: common.build_shifted_cln(
        op, 6, shift_hz=2000., first_stages=2))
    H, outputs = common.timed(lambda: common.source_grams(base, setup, op, model.basis))
    omega = 2*np.pi*setup.params.frequency_hz

    def evaluate():
        x = np.linalg.solve(model.K+1j*omega*model.M,
                            model.B*setup.params.current_rms_a)
        return omega**2*np.einsum('i,eij,j->e', x.conj(), H, x).real

    _, online = common.timed(evaluate, 20)
    report = dict(full_dofs=op.full_dof_count, assembly=assembly,
                  standalone_builds={'6': dict(build=build, outputs=outputs)},
                  rows=[dict(method='two_point', order=6, online=online)],
                  time_s=args.time, native_sha256=common.sha(source),
                  snapshot_sha256=common.sha(reference/f'state_{step:04d}.npz'))
    common.write_json(out/'report.json', report)
    print(out/'report.json')


if __name__ == '__main__':
    main()
