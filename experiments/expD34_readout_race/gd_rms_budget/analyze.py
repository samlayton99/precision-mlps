"""Measured endpoint tables, complete run accounting, and exact group curves."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .prepare import atomic_json, atomic_npz
from .run import clean, load_checkpoint


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in clean(row).items()})


def endpoint_rows(folder, metadata, horizon):
    path = folder/f'step_{horizon:07d}.npz'
    if not path.exists():
        path = folder/'latest.npz'
    if not path.exists():
        return [dict(c, horizon=horizon, status='incomplete', applicable=False) for c in metadata['cases']], []
    state, history, _, driver_step = load_checkpoint(path)
    if driver_step > horizon:
        raise ValueError(f'Missing immutable {horizon} snapshot in {folder}')
    rows, checks = [], []
    times = np.asarray(history['driver_step'])
    after = times > metadata['config']['origin']
    width = metadata['config']['width']
    for i, case in enumerate(metadata['cases']):
        completed = int(state['step'][i]) == horizon
        row = dict(case, horizon=horizon, backend=metadata['backend'], hardware=metadata.get('hardware'),
                   **{key: value[i] for key, value in state.items()
                      if key not in ('p', 'r', 'g', 'first_bad_p', 'first_audit_p')})
        row['status'] = 'complete' if completed else ('nonfinite' if not state['alive'][i] else 'incomplete')
        row['last_finite_rms'] = float(np.sqrt(np.mean(state['p'][i, :width]**2)))
        row['slope'] = row['last_finite_rms'] if completed else None
        row['E'] = float(np.sqrt(2*state['loss'][i]))
        row['s0'] = float(np.sqrt(state['ref_A'][i]/width))
        row['E0'] = float(np.sqrt(2*state['ref_L'][i]))
        row['ceiling_ratio'] = float(state['B'][i]/18.375)
        row['applicable'] = bool(completed and state['prefix_valid'][i]
                                  and state['audit_failures'][i] == 0 and np.isfinite(state['B'][i]))
        row['checkpoint'] = str(path)
        expected_updates = max(0, int(state['step'][i])-metadata['config']['origin'])
        assert int(state['processed'][i]) == expected_updates
        np.testing.assert_allclose(state['A'][i], np.sum(state['p'][i, :width]**2), rtol=2e-13, atol=2e-13)
        if expected_updates:
            K = np.max(np.asarray(history['block_K'])[after, i])
            C = np.min(np.asarray(history['block_C'])[after, i])
            D = np.min(np.asarray(history['block_min_D'])[after, i])
            np.testing.assert_array_equal(state['K'][i], K)
            np.testing.assert_array_equal(state['C'][i], C)
            np.testing.assert_array_equal(state['min_D'][i], D)
            expected_B = np.sqrt((state['ref_A'][i]+4*K*row['E0']+case['eta']*row['E0']**2)/width)
            np.testing.assert_allclose(state['B'][i], expected_B, rtol=2e-13, atol=2e-13)
            a0, kk, e0, en, eta, l0, ln, an = state['D_inputs'][i]
            reconstructed_D = a0+4*kk*(e0-en)+2*eta*(l0-ln)-an
            np.testing.assert_allclose(state['min_D'][i], reconstructed_D, atol=2e-12, rtol=2e-12)
            checks.append(dict(run_id=case['run_id'], horizon=horizon,
                               processed_updates=expected_updates,
                               ceiling_reconstruction_error=float(abs(state['B'][i]-expected_B)),
                               slack_reconstruction_error=float(abs(state['min_D'][i]-reconstructed_D))))
        rows.append(clean(row))
    return rows, checks


def summarize(rows):
    result = []
    for horizon in (200000, 400000):
        for group in range(9):
            selected = [r for r in rows if r['horizon'] == horizon and r['group'] == group]
            assert len(selected) == 32
            complete = [r for r in selected if r['status'] == 'complete']
            eligible = [r for r in complete if r['applicable']]
            slopes = np.array([r['slope'] for r in complete])
            bounds = np.array([r['B'] for r in eligible])
            cvalues = [r['C'] for r in selected if r.get('C') is not None]
            first = selected[0]
            summary = dict(horizon=horizon, eta=first['eta'], initialization_scale=first['initialization_scale'],
                           group=group, intended=32, completed=len(complete), applicable=len(eligible),
                           nonfinite=sum(r['status'] == 'nonfinite' for r in selected),
                           incomplete=sum(r['status'] == 'incomplete' for r in selected),
                           failed_decrease=sum(r.get('bad', 0) > 0 for r in selected),
                           unresolved=sum(r.get('unresolved', 0) > 0 for r in selected),
                           audit_failed=sum(r.get('audit_failures', 0) > 0 for r in selected),
                           c_min=min(cvalues) if cvalues else None,
                           K_max=max((r['K'] for r in selected if r.get('K') is not None), default=None),
                           applicable_below_quill=int(np.sum(bounds < 18.375)),
                           stationary_updates=sum(r.get('stationary', 0) for r in selected),
                           processed_updates=sum(r.get('processed', 0) for r in selected))
            for name, values in (('slope', slopes), ('ceiling', bounds), ('ceiling_ratio', bounds/18.375)):
                summary.update({name+'_mean': float(np.mean(values)) if len(values) else None,
                                name+'_median': float(np.median(values)) if len(values) else None,
                                name+'_max': float(np.max(values)) if len(values) else None})
            result.append(summary)
    for group in range(9):
        early, late = [r for r in result if r['group'] == group]
        if early['c_min'] is not None and late['c_min'] is not None:
            assert late['c_min'] <= early['c_min']
    return result


def actual_runtime(root, tasks):
    """Reconstruct this uninterrupted campaign's milestones from worker logs."""
    starts, finishes, aggregates = [], {200000: [], 400000: []}, {}
    for task in tasks:
        folder = root/'runs'/task['task_id']
        progress = json.loads((folder/'progress.json').read_text())
        timings = json.loads((folder/'timings.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        if any(t['start_step'] != 0 for t in timings):
            raise ValueError('Resumed jobs require accounting for each invocation separately')
        start = progress['updated_unix']-progress['elapsed']
        starts.append(start)
        elapsed = {200000: next(t['elapsed'] for t in timings if t['step'] == 200000),
                   400000: result['elapsed']}
        totals = aggregates.setdefault(task['backend'], {200000: 0., 400000: 0.})
        for horizon in elapsed:
            totals[horizon] += elapsed[horizon]
            finishes[horizon].append(start+elapsed[horizon])
    return dict(from_first_training_start_seconds={h: max(f)-min(starts) for h, f in finishes.items()},
                aggregate_worker_seconds=aggregates,
                initial_staging_and_validation_excluded=True,
                includes_between_batch_scheduling=True)


def summarize_histories(parts, rows, origin):
    """Pool per-run quantities across backends before taking function quantiles."""
    curves, checks = {}, []
    for group, batches in parts.items():
        steps = batches[0]['steps']
        for batch in batches:
            np.testing.assert_array_equal(batch['steps'], steps)
        keep = steps >= origin
        steps = steps[keep]
        if 'steps' in curves:
            np.testing.assert_array_equal(curves['steps'], steps)
        curves['steps'] = steps
        values = np.concatenate([b['values'][keep] for b in batches], axis=1)
        eligible = np.concatenate([b['eligible'][keep] for b in batches], axis=1)
        alive = np.concatenate([b['alive'][keep] for b in batches], axis=1)
        assert values.shape == (len(steps), 32, 3)
        values[:, :, :2] = np.where(alive[:, :, None], values[:, :, :2], np.nan)
        values[:, :, 2] = np.where(eligible, values[:, :, 2], np.nan)
        quantiles = np.full((len(steps), 3, 3), np.nan)
        # Axes: saved state, quantile (25/50/75%), quantity (K/RMS/ceiling).
        for column in range(3):
            available = np.any(np.isfinite(values[:, :, column]), axis=1)
            quantiles[available, :, column] = np.nanquantile(
                values[available, :, column], [.25, .5, .75], axis=1).T
        curves[f'group_{group}'] = quantiles
        curves[f'eligible_{group}'] = eligible.sum(axis=1)
        curves[f'alive_{group}'] = alive.sum(axis=1)
        maximum_ceiling = np.full(len(steps), np.nan)
        available = np.any(eligible, axis=1)
        maximum_ceiling[available] = np.nanmax(values[available, :, 2], axis=1)
        curves[f'ceiling_max_{group}'] = maximum_ceiling
        for horizon in (200000, 400000):
            index = int(np.flatnonzero(steps == horizon)[0])
            selected = [r for r in rows if r['group'] == group and r['horizon'] == horizon]
            complete = [r for r in selected if r['status'] == 'complete']
            applicable = [r for r in complete if r['applicable']]
            assert len(complete) == 32
            expected = np.column_stack([
                np.quantile([r['K'] for r in complete], [.25, .5, .75]),
                np.quantile([r['slope'] for r in complete], [.25, .5, .75]),
                np.quantile([r['B'] for r in applicable], [.25, .5, .75])])
            np.testing.assert_allclose(quantiles[index], expected, rtol=2e-13, atol=2e-13)
            expected_max = max(r['B'] for r in applicable)
            np.testing.assert_allclose(maximum_ceiling[index], expected_max, rtol=2e-13, atol=2e-13)
            assert curves[f'eligible_{group}'][index] == len(applicable)
            checks.append(dict(group=group, horizon=horizon, functions=len(complete),
                               eligible=len(applicable), K_median=expected[1, 0],
                               slope_median=expected[1, 1], ceiling_median=expected[1, 2],
                               ceiling_max=expected_max,
                               max_ceiling_error=float(abs(maximum_ceiling[index]-expected_max)),
                               max_quantile_error=float(np.max(abs(quantiles[index]-expected)))))
    return curves, checks


def analyze(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    assignment = json.loads((root/'assignment.json').read_text())
    with np.load(root/'inputs.npz') as z:
        initial = z['initial'].copy()
        x, y = z['x'].copy(), z['y'].copy()
    rows, checks, curve_parts, seen = [], [], {}, set()
    history_parts = {}
    metadata_sources = []
    for task in assignment['tasks']:
        folder = root/'runs'/task['task_id']
        if not (folder/'batch.json').exists():
            metadata = dict(cases=[manifest['runs'][i] for i in task['indices']], backend=task['backend'], config=manifest['config'])
        else:
            metadata = json.loads((folder/'batch.json').read_text())
            metadata['hardware'] = json.loads((folder/'environment.json').read_text())['device']
            assert metadata['indices'] == task['indices']
            assert metadata['role'] == 'scientific' and metadata['backend'] == task['backend']
            metadata_sources.append((metadata['kernel_sha256'], metadata['runner_sha256'],
                                     metadata['input_sha256'], metadata['source_revision']))
            origin, _, _, _ = load_checkpoint(folder/'step_0030000.npz')
            original, _, _, _ = load_checkpoint(folder/'step_0000000.npz')
            for i, case in enumerate(metadata['cases']):
                np.testing.assert_array_equal(original['p'][i], initial[case['initial_index']])
        for case in metadata['cases']:
            assert case['run_id'] not in seen
            seen.add(case['run_id'])
        for horizon in (200000, 400000):
            rr, cc = endpoint_rows(folder, metadata, horizon)
            rows.extend(rr)
            checks.extend(cc)
            if (folder/f'step_{horizon:07d}.npz').exists():
                with np.load(folder/f'step_{horizon:07d}.npz') as z:
                    np.testing.assert_array_equal(z['state__ref_A'], origin['A'])
                    np.testing.assert_array_equal(z['state__ref_L'], origin['loss'])
        final = folder/'step_0400000.npz'
        if final.exists():
            with np.load(final) as z:
                curve_parts.setdefault(task['group'], []).append(z['envelope'].copy())
                history_parts.setdefault(task['group'], []).append(dict(
                    steps=z['hist__driver_step'].copy(),
                    values=np.stack([z['hist__K'], z['hist__slope'], z['hist__B']], axis=-1),
                    eligible=z['hist__applicable'].copy(), alive=z['hist__alive'].copy()))
                np.testing.assert_array_equal(z['state__ref_A'], origin['A'])
                np.testing.assert_array_equal(z['state__ref_L'], origin['loss'])
                for i, case in enumerate(metadata['cases']):
                    p = z['state__p'][i]
                    gamma, bias, readout = p[:-1].reshape(3, -1)
                    residual = np.tanh(x[:, None]*gamma+bias) @ readout+p[-1]-y[case['target_index']]
                    np.testing.assert_allclose(z['state__r'][i], residual, rtol=2e-12, atol=2e-13)
                    np.testing.assert_allclose(z['state__loss'][i], .5*np.mean(residual**2), rtol=2e-12, atol=2e-13)
    assert len(seen) == 288
    assert len(set(metadata_sources)) <= 1, 'Scientific runs used different numerical source/input packages'
    summaries = summarize(rows)
    write_csv(root/'per_run_metrics.csv', rows)
    write_csv(root/'summary_tables.csv', summaries)
    write_csv(root/'artifact_checks.csv', checks)
    atomic_json(root/'summary.json', clean(summaries))
    curve_checks = 0
    if len(curve_parts) == 9 and all(len(parts) == 2 for parts in curve_parts.values()):
        curves = {}
        for group, parts in curve_parts.items():
            assert all(p.shape == (400000, 5) for p in parts)
            curves[f'group_{group}'] = np.column_stack((np.maximum(parts[0][:, :3], parts[1][:, :3]),
                                                       parts[0][:, 3:]+parts[1][:, 3:]))
            for horizon in (200000, 400000):
                group_rows = [r for r in rows if r['group'] == group and r['horizon'] == horizon]
                eligible = [r for r in group_rows if r['applicable']]
                complete = [r for r in group_rows if r['status'] == 'complete']
                if len(complete) == 32:
                    expected = [max(r['K'] for r in group_rows), max(r['slope'] for r in complete),
                                max((r['B'] for r in eligible), default=-np.inf), len(eligible), 32]
                    np.testing.assert_allclose(curves[f'group_{group}'][horizon-1], expected,
                                               rtol=2e-13, atol=2e-13)
                    curve_checks += 1
        atomic_npz(root/'group_curves.npz', **curves)
        quantiles, quantile_checks = summarize_histories(history_parts, rows, manifest['config']['origin'])
        after_origin = quantiles['steps'] > manifest['config']['origin']
        for group in range(9):
            np.testing.assert_array_equal(
                quantiles[f'ceiling_max_{group}'][after_origin],
                curves[f'group_{group}'][quantiles['steps'][after_origin]-1, 2])
        atomic_npz(root/'group_quantiles.npz', **quantiles)
        write_csv(root/'median_aggregation_checks.csv', quantile_checks)
    final_rows = {r['run_id']: r for r in rows if r['horizon'] == 400000}
    for case in manifest['runs']:
        r = final_rows[case['run_id']]
        case.update(status=r['status'], state_step=r.get('step', 0),
                    applicable_400k=r['applicable'], hardware=r.get('hardware'),
                    checkpoint=r.get('checkpoint'))
    manifest['completion'] = dict(intended=288, completed=sum(r['status'] == 'complete' for r in final_rows.values()),
                                  nonfinite=sum(r['status'] == 'nonfinite' for r in final_rows.values()),
                                  incomplete=sum(r['status'] == 'incomplete' for r in final_rows.values()),
                                  applicable=sum(r['applicable'] for r in final_rows.values()),
                                  processed_updates=sum(r.get('processed', 0) for r in final_rows.values()),
                                  artifact_checks=len(checks), figure_endpoint_checks=curve_checks,
                                  source_consistent=len(set(metadata_sources)) == 1)
    if manifest['completion']['completed'] == 288:
        runtime = actual_runtime(root, assignment['tasks'])
        runtime['figure_endpoint_aggregation_checks'] = curve_checks
        atomic_json(root/'actual_runtime.json', runtime)
    atomic_json(root/'manifest.json', manifest)
    atomic_json(root/'completion.json', manifest['completion'])
    print(json.dumps(manifest['completion']))
    print(json.dumps(summaries))
    return rows, summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    analyze(args.root)
