"""Audit G.3 input envelopes and comparisons separately, at every update."""
import argparse
import csv
import json
import math
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

MODELS = ('generic', 'projected', 'target')
FIELDS = ('C4', 'C6', 'C10', 'C14', 'tracking_norm')
A3 = math.sqrt(6)/8
A5 = (2/15)*2**2.5*5**2.5/6**3
A7 = (17/315)*2**3.5*7**3.5/8**4
C3, C5, C7 = 4*A3, 6*A5, 8*A7
ROUND = 256*np.finfo(np.float64).eps


@jax.jit
def recurrence(inputs, radius0, residual_cap, width, target):
    """Equation (G.6), left-endpoint inputs, three published choices."""
    b3, d3, tau3, tau5 = target[:4]

    def step(radius, row):
        c4, c6, c10, c14, tracking = row
        s4 = c4*radius**4/width
        s6 = c6*radius**6/width**2
        root6 = jnp.sqrt(c6)*radius**3/width
        root10 = jnp.sqrt(c10)*radius**5/width**2
        root14 = jnp.sqrt(c14)*radius**7/width**3
        cap = jnp.minimum(A3*s4, b3*s4+A5*s6)
        generic = C3*residual_cap*root6
        projected = jnp.minimum(generic, residual_cap*(d3*root6+C5*root10))
        cubic = d3*root6*(tau3+cap)+C5*residual_cap*root10
        quintic = (d3*root6*tau3+C5*root10*tau5
                   +(d3*root6+C5*root10)*cap+C7*residual_cap*root14)
        refined = jnp.minimum(projected, jnp.minimum(cubic, quintic))
        selected = jnp.array([generic[0], projected[1], refined[2]])
        next_radius = radius+.002*(selected+tracking)
        # Overflow occurs only after the useful comparison has ended. Infinity
        # represents a vacuous upper bound; it never repairs a failed criterion.
        next_radius = jnp.where(jnp.isfinite(next_radius), next_radius, jnp.inf)
        return next_radius, next_radius

    initial = jnp.full(3, radius0)
    _, result = jax.lax.scan(step, initial, inputs[:-1])
    return jnp.concatenate((initial[None], result))


def compare(inputs, case):
    target = case['target_structure']
    values = np.array([target[k] for k in ('B3', 'D3', 'tau3', 'tau5')])
    radius = np.asarray(recurrence(inputs, math.sqrt(case['M0']), case['E0'], case['width'], values))
    with np.errstate(over='ignore', invalid='ignore'):
        s4 = inputs[:, 0, None]*radius**4/case['width']
        s6 = inputs[:, 1, None]*radius**6/case['width']**2
        cap = np.minimum(A3*s4, target['B3']*s4+A5*s6)
        cap = np.where(np.isfinite(cap), cap, np.inf)
        slope = case['h']*radius/math.sqrt(case['width'])
        floor = np.maximum(0., target['fine_norm']-cap)/target['target_norm']
    return dict(radius=radius, capacity=cap, slope=slope, floor=floor)


def duration(curve, checkpoints):
    valid = (curve['slope'] < .25) & (curve['floor'] > .01)
    bad = np.flatnonzero(~valid)
    if not len(bad):
        return len(valid)-1, None
    first = int(bad[0])
    # Strictly preceding original checkpoint, including failure at a checkpoint.
    previous = int(checkpoints[max(0, np.searchsorted(checkpoints, first, side='left')-1)])
    return previous, first


def check_leq(left, right):
    left, right = np.broadcast_arrays(np.asarray(left), np.asarray(right))
    finite = np.isfinite(left) & np.isfinite(right)
    error = np.where(finite, left-right, -np.inf)
    tolerance = ROUND*np.maximum(1., np.maximum(np.abs(left), np.abs(right)))
    scaled = np.divide(error, tolerance, out=np.full_like(error, -np.inf), where=finite)
    worst = int(np.argmax(error))
    relative = np.divide(error, np.abs(left), out=np.zeros_like(error), where=finite & (left != 0))
    failed = np.flatnonzero(error > tolerance)
    return dict(checked_states=int(left.size), finite_comparisons=int(np.sum(finite)),
                raw_positive_count=int(np.sum(error > 0)), violations=int(np.sum(error > tolerance)),
                first_violation_update=25000+int(failed[0]) if len(failed) else None,
                largest_signed_excess=float(error[worst]), global_step=25000+worst,
                left_at_worst=float(left[worst]), right_at_worst=float(right[worst]),
                tolerance_at_worst=float(tolerance[worst]), max_scaled_excess=float(np.max(scaled)),
                maximum_relative_undershoot=float(np.max(relative)))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline(root):
    """Reconstruct the manuscript's discrete interpolation calculation alone."""
    manifest = json.loads((root/'manifest.json').read_text())
    rows = []
    for case in manifest['cases']:
        with np.load(root/'inputs'/f"{case['run_id']}.npz") as z:
            checkpoints = z['steps'].copy()
            inputs = np.column_stack([np.interp(np.arange(100001), checkpoints, z['recorded'][:, k])
                                      for k in range(5)])
        result = compare(inputs, case)
        for i, model in enumerate(MODELS):
            useful, failed = duration({k: v[:, i] for k, v in result.items()}, checkpoints)
            rows.append(dict(run_id=case['run_id'], cohort=case['cohort'], model=model,
                             duration=useful, first_failed_update=failed))
    write_csv(root/'interpolated_durations.csv', rows)
    grouped = []
    for cohort in ('primary', 'confirmation', 'wider'):
        for model in MODELS:
            values = [r['duration'] for r in rows if r['cohort'] == cohort and r['model'] == model]
            grouped.append(dict(cohort=cohort, model=model, runs=len(values),
                                median_duration=float(np.median(values)), minimum_duration=min(values),
                                full_interval_count=sum(v == 100000 for v in values)))
    (root/'interpolated_summary.json').write_text(json.dumps(grouped, indent=2)+'\n')
    print(json.dumps(grouped), flush=True)


def analyze(root, replays):
    manifest = json.loads((root/'manifest.json').read_text())
    archived = list(csv.DictReader((root/'archived_comparisons.csv').open()))
    archived = {(r['study'], r['target'], int(float(r['width'])), int(float(r['seed'])), r['model']): r
                for r in archived if r['kind'] == 'gd' and float(r['dt']) == .002}
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    comparison_rows, envelope_rows, checks, cap_rows, replay_rows = [], [], [], [], []
    curves = {}
    for case in manifest['cases']:
        run_id = case['run_id']
        with np.load(root/'inputs'/f'{run_id}.npz') as z:
            checkpoints = z['steps'].copy()
            interpolated = np.column_stack([np.interp(np.arange(100001), checkpoints, z['recorded'][:, k])
                                            for k in range(5)])
        old_curve = compare(interpolated, case)
        actual_file = replays/f'{run_id}.npz'
        if not actual_file.exists():
            raise FileNotFoundError(f'No completed every-update evidence: {actual_file}')
        replay = json.loads(actual_file.with_suffix('.json').read_text())
        assert replay['completed_updates'] == 100000
        assert replay['input_sha256'] == case['input_sha256']
        with np.load(actual_file) as z:
            actual = z['actual'].copy()
        assert actual.shape == (100001, 12) and np.all(np.isfinite(actual))
        replay_rows.append(dict(run_id=run_id, native_parameter_max_abs=replay['native_replay']['max_abs'],
            instrumented_parameter_max_abs=max(v['max_abs'] for v in replay['parameter_checks'].values()),
            saved_diagnostic_max_abs=replay['saved_diagnostics']['max_abs'],
            independent_diagnostic_max_abs=replay['independent_diagnostics']['max_abs'],
            native_passed=replay['native_replay']['passed'],
            parameter_passed=all(v['passed'] for v in replay['parameter_checks'].values()),
            diagnostics_passed=replay['saved_diagnostics']['passed'],
            independent_passed=replay['independent_diagnostics']['passed']))
        new_curve = compare(actual[:, :5], case)
        for k, field in enumerate(FIELDS):
            count = 100000 if field == 'tracking_norm' else 100001
            saved_steps = checkpoints[checkpoints < count]
            saved_actual, saved_interp = actual[saved_steps, k], interpolated[saved_steps, k]
            saved_tol = ROUND*np.maximum(1., np.maximum(abs(saved_actual), abs(saved_interp)))
            checkpoint_violations = int(np.sum(saved_actual-saved_interp > saved_tol))
            envelope_rows.append(dict(run_id=run_id, cohort=case['cohort'], field=field,
                checkpoint_violations=checkpoint_violations,
                **check_leq(actual[:count, k], interpolated[:count, k])))
        for field, position in (('total_residual_cap', 8), ('fine_residual_cap', 9)):
            cap_rows.append(dict(run_id=run_id, field=field,
                                maximum_ratio=float(np.max(actual[:, position])/case['E0']),
                                **check_leq(actual[:, position], case['E0'])))
        cap_rows.append(dict(run_id=run_id, field='positive_coarse_gram', maximum_ratio=None,
                            **check_leq(np.zeros(len(actual)), actual[:, 10])))
        for source_name, current in (('interpolated', old_curve), ('per_update', new_curve)):
            for i, model in enumerate(MODELS):
                curve = {k: v[:, i] for k, v in current.items()}
                useful, first_failed = duration(curve, checkpoints)
                old = archived[(case['study'], case['target'], case['width'], case['seed'], model)]
                comparison_rows.append(dict(run_id=run_id, cohort=case['cohort'], model=model,
                    source=source_name, duration=useful, first_failed_update=first_failed,
                    archived_duration=float(old['useful_horizon']),
                    final_slope_ceiling=float(curve['slope'][-1]),
                    final_error_floor=float(curve['floor'][-1])))
                measured_error = actual[:, 8]/case['target_structure']['target_norm']
                pairs = (('radius', actual[:, 5], curve['radius']),
                         ('non_affine_output', actual[:, 6], curve['capacity']),
                         ('slope', case['h']*actual[:, 7], curve['slope']),
                         ('error_floor', curve['floor'], measured_error))
                for name, left, right in pairs:
                    checks.append(dict(run_id=run_id, cohort=case['cohort'], model=model,
                                       source=source_name, check=name, **check_leq(left, right)))
                curves[f'{run_id}__{source_name}__{model}'] = np.column_stack([
                    checkpoints, curve['radius'][checkpoints], curve['capacity'][checkpoints],
                    curve['slope'][checkpoints], curve['floor'][checkpoints]])
        print(json.dumps(dict(run=run_id, analyzed=True)), flush=True)
    groups = []
    for cohort in ('primary', 'confirmation', 'wider'):
        for model in MODELS:
            selected = [r for r in comparison_rows if r['cohort'] == cohort and r['model'] == model]
            for source_name in ('archived', 'interpolated', 'per_update'):
                rows = [r for r in selected if r['source'] == ('interpolated' if source_name == 'archived' else source_name)]
                values = np.array([r['archived_duration' if source_name == 'archived' else 'duration'] for r in rows])
                groups.append(dict(cohort=cohort, model=model, source=source_name, runs=len(rows),
                    median_duration=float(np.median(values)), minimum_duration=float(np.min(values)),
                    full_interval_count=int(np.sum(values == 100000))))
    write_csv(output/'durations.csv', comparison_rows)
    write_csv(output/'table5_comparison.csv', groups)
    write_csv(output/'diagnostic_envelopes.csv', envelope_rows)
    write_csv(output/'comparison_checks.csv', checks)
    write_csv(output/'residual_and_gram_checks.csv', cap_rows)
    write_csv(output/'replay_checks.csv', replay_rows)
    np.savez_compressed(output/'checkpoint_curves.npz', **curves)
    paired = {(r['run_id'], r['model']): r for r in comparison_rows if r['source'] == 'interpolated'}
    changes = [dict(run_id=r['run_id'], model=r['model'], old=paired[(r['run_id'], r['model'])]['duration'],
                    verified=r['duration']) for r in comparison_rows if r['source'] == 'per_update'
               and r['duration'] != paired[(r['run_id'], r['model'])]['duration']]
    summary = dict(completed_runs=len(replay_rows), evaluated_states=58*100001,
                   executed_updates=58*100000, tolerance=f'256 eps64 * max(1, abs(lhs), abs(rhs)); eps64={np.finfo(float).eps}',
                   tables=groups,
                   duration_changes=changes,
                   diagnostic_envelope_violations={f: sum(r['violations'] for r in envelope_rows if r['field'] == f) for f in FIELDS},
                   diagnostic_checkpoint_violations={f: sum(r['checkpoint_violations'] for r in envelope_rows if r['field'] == f) for f in FIELDS},
                   runs_with_envelope_violations={f: sum(r['violations'] > 0 for r in envelope_rows if r['field'] == f) for f in FIELDS},
                   diagnostic_worst={f: max((r for r in envelope_rows if r['field'] == f), key=lambda r: r['largest_signed_excess']) for f in FIELDS},
                   comparison_violations={source: {k: sum(r['violations'] for r in checks if r['source'] == source and r['check'] == k)
                                          for k in ('radius', 'non_affine_output', 'slope', 'error_floor')}
                                          for source in ('interpolated', 'per_update')},
                   residual_cap_violations=sum(r['violations'] for r in cap_rows),
                   minimum_coarse_eigenvalue=min(r['right_at_worst'] for r in cap_rows if r['field'] == 'positive_coarse_gram'),
                   missing_runs=[], nonfinite_diagnostics=0)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--replays', type=Path)
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    if args.baseline_only:
        baseline(args.root)
    else:
        assert args.replays is not None
        analyze(args.root, args.replays)
