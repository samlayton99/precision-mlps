"""Small independent checks for the G.3 replay and discrete comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

import analyze
import replay


def verify(source, output):
    native, advance, observe = replay.functions(source)
    from experiments.expD34_readout_race import population_concentration as pc
    x = np.linspace(-.95, .95, 24)
    y = np.sin(2*x)
    p = np.random.default_rng(7).normal(0, .1, 25)
    instrumented, diagnostics = advance(p, x, y, steps=7)
    unchanged = native(p, x, y, .002, 7, 'gd')
    np.testing.assert_allclose(instrumented, unchanged, atol=2e-15, rtol=2e-14)
    np.testing.assert_allclose(np.asarray(observe(p, x, y))[:5],
                               replay.numpy_observe(p, x, y), atol=2e-15, rtol=2e-14)
    target = pc.target_structure(x, y)
    case = dict(target_structure=target, width=8, M0=float(p[:-1]@p[:-1]), E0=1., h=.1)
    fields = np.asarray(diagnostics)[:, :5]
    compared = analyze.compare(fields, case)
    for i, key in enumerate(analyze.MODELS):
        radius = np.sqrt(case['M0'])
        independent = [radius]
        for row in fields[:-1]:
            bound = pc.bounds(radius, dict(width=8, **dict(zip(analyze.FIELDS, row))), target, 1.)
            radius += .002*(bound[key]+row[4])
            independent.append(radius)
        np.testing.assert_allclose(compared['radius'][:, i], independent, atol=2e-15, rtol=2e-14)
    checkpoints = np.array([0, 5, 10])
    for failed, expected in ((7, (5, 7)), (5, (0, 5)), (11, (10, None))):
        curve = dict(slope=np.zeros(11), floor=np.arange(11) < failed)
        assert analyze.duration(curve, checkpoints) == expected
    audit = analyze.check_leq(np.array([1., 1.+np.finfo(float).eps, 1.1]), np.ones(3))
    assert audit['raw_positive_count'] == 2 and audit['violations'] == 1
    assert audit['first_violation_update'] == audit['global_step'] == 25002
    result = dict(instrumented_updates_match_original=True, independent_diagnostics=True,
                  three_scalar_recurrences_match_original_formulas=True, duration_indexing=True,
                  raw_roundoff_and_substantive_violations_distinguished=True,
                  parameter_difference=float(np.max(abs(instrumented-unchanged))))
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.source, args.output)
