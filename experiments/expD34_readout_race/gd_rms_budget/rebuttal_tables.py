"""Extract the two 400k rebuttal tables from audited scientific checkpoints.

Only CSV/JSON evidence is generated here. Markdown tables are authored directly.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import endpoint_rows, write_csv
from .prepare import atomic_json


def extract(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    assignment = json.loads((root/'assignment.json').read_text())
    config = manifest['config']
    origin, horizon, width = 30000, 400000, 196
    assert (config['origin'], config['width'], config['training_points']) == (origin, width, 1024)
    assert config['dtype'] == 'float64' and config['expected_runs'] == 288
    targets = set(manifest['provenance']['target_registry'])
    assert len(targets) == 32
    rows, trajectory_rows, source_paths, formula_errors = [], [], [], []
    for task in assignment['tasks']:
        assert task['role'] == 'scientific'
        folder = root/'runs'/task['task_id']
        metadata = json.loads((folder/'batch.json').read_text())
        assert metadata['role'] == 'scientific' and metadata['indices'] == task['indices']
        assert [c['run_id'] for c in metadata['cases']] == [
            manifest['runs'][i]['run_id'] for i in task['indices']]
        final_path, origin_path = folder/'step_0400000.npz', folder/'step_0030000.npz'
        # Require the actual immutable endpoint, never a fallback checkpoint.
        with np.load(final_path) as final, np.load(origin_path) as restart:
            assert int(final['driver_step']) == horizon
            np.testing.assert_array_equal(final['state__step'], horizon)
            np.testing.assert_array_equal(restart['state__step'], origin)
            np.testing.assert_array_equal(final['state__ref_A'], restart['state__A'])
            np.testing.assert_array_equal(final['state__ref_L'], restart['state__loss'])
            steps = final['hist__driver_step']
            assert steps[-1] == horizon and origin in steps
            np.testing.assert_array_equal(np.diff(steps[steps >= origin]), config['record_every'])
            np.testing.assert_array_equal(final['hist__processed'], np.broadcast_to(
                np.maximum(steps-origin, 0)[:, None], final['hist__processed'].shape))
        # Existing figure-analysis code verifies cumulative K/c/slack against
        # block extrema covering every executed update, plus RMS and ceilings.
        batch_rows, _ = endpoint_rows(folder, metadata, horizon)
        source_paths.append(dict(origin=str(origin_path), endpoint=str(final_path)))
        for r in batch_rows:
            assert r['status'] == 'complete', r['run_id']
            assert r['processed'] == horizon-origin
            assert r['nonzero']+r['stationary'] == r['processed']
            assert r['c_step'] == -1 or origin <= r['c_step'] < horizon
            assert r['k_step'] == -1 or origin <= r['k_step'] < horizon
            values = [r[k] for k in ('K', 's0', 'E0', 'slope', 'B')]
            assert np.all(np.isfinite(values)), r['run_id']
            if r['C'] is None:
                assert r['stationary'] == r['processed'], r['run_id']
            else:
                assert np.isfinite(r['C']), r['run_id']
            recomputed = np.sqrt(r['s0']**2+(4*r['K']*r['E0']+r['eta']*r['E0']**2)/width)
            np.testing.assert_allclose(r['B'], recomputed, rtol=2e-13, atol=2e-13)
            formula_errors.append(float(abs(r['B']-recomputed)))
            # Retain the recorded FP64 ceiling after independent formula checking.
            trajectory_rows.append(dict(function=r['target'], run_id=r['run_id'],
                learning_rate=r['eta'], initialization_scale=r['initialization_scale'],
                seed=r['seed'], K_r=r['K'], c_min_r=r['C'], s0_r=r['s0'],
                E0_r=r['E0'], s_final_r=r['slope'], ceiling_r=r['B']))
        rows.extend(batch_rows)
    assert len(rows) == len({r['run_id'] for r in rows}) == 288
    assert {r['run_id'] for r in rows} == {r['run_id'] for r in manifest['runs']}
    assert {r['seed'] for r in rows} == {config['seed']}
    summary = json.loads((root/'summary.json').read_text())
    table1, table2, group_checks = [], [], []
    with np.load(root/'group_quantiles.npz') as curves, np.load(root/'group_curves.npz') as maxima:
        endpoint = int(np.flatnonzero(curves['steps'] == horizon)[0])
        for eta in (.01, .001, .0001):
            for gain in (1, 2, 4):
                group = [r for r in rows if r['eta'] == eta and r['initialization_scale'] == gain]
                assert len(group) == 32 and {r['target'] for r in group} == targets
                group_id = group[0]['group']
                allowance = np.array([r['K'] for r in group])
                ceilings = np.array([r['B'] for r in group])
                slopes = np.array([r['slope'] for r in group])
                defined_c = [r['C'] for r in group if r['C'] is not None]
                label = 'default (1x)' if gain == 1 else f'{gain}x'
                t1 = dict(learning_rate=eta, initialization=label,
                          min_c_n=min(defined_c) if defined_c else None,
                          median_K_obs=float(np.median(allowance)), max_K_obs=float(np.max(allowance)))
                t2 = dict(learning_rate=eta, initialization=label,
                          median_measured_RMS_slope=float(np.median(slopes)),
                          median_RMS_ceiling=float(np.median(ceilings)),
                          max_RMS_ceiling=float(np.max(ceilings)))
                expected = np.array([t1['median_K_obs'], t2['median_measured_RMS_slope'],
                                     t2['median_RMS_ceiling'], t2['max_RMS_ceiling']])
                plotted = np.r_[curves[f'group_{group_id}'][endpoint, 1],
                                curves[f'ceiling_max_{group_id}'][endpoint]]
                np.testing.assert_allclose(plotted, expected, rtol=2e-13, atol=2e-13)
                np.testing.assert_array_equal(maxima[f'group_{group_id}'][horizon-1, 0], t1['max_K_obs'])
                stored = next(r for r in summary if r['horizon'] == horizon and r['group'] == group_id)
                assert stored['c_min'] == t1['min_c_n']
                table1.append(t1)
                table2.append(t2)
                group_checks.append(dict(learning_rate=eta, initialization_scale=gain,
                    unique_trajectories=len(group), applicable=sum(r['applicable'] for r in group),
                    ceilings_below_quill=int(np.sum(ceilings < 18.375)),
                    figure_endpoint_max_absolute_error=float(np.max(abs(plotted-expected)))))
    output = root/'rebuttal_tables'
    output.mkdir(exist_ok=True)
    trajectory_rows.sort(key=lambda r: (-r['learning_rate'], r['initialization_scale'], r['function']))
    write_csv(output/'table_R1.csv', table1)
    write_csv(output/'table_R2.csv', table2)
    write_csv(output/'per_trajectory.csv', trajectory_rows)
    verification = dict(trajectories=288, groups=group_checks, paired_seed=config['seed'],
        width=width, training_points=1024, origin_state=origin, endpoint_state=horizon,
        first_executed_update=origin, last_executed_update=horizon-1,
        processed_updates=sum(r['processed'] for r in rows),
        stationary_updates=sum(r['stationary'] for r in rows),
        failed_decrease_updates=sum(r['bad'] for r in rows),
        unresolved_updates=sum(r['unresolved'] for r in rows),
        audit_failures=sum(r['audit_failures'] for r in rows),
        missing_trajectories=0, nonfinite_trajectories=0, backend_validation_runs_included=0,
        all_sufficient_decrease=all(r['decrease_valid'] and r['unresolved'] == 0 for r in rows),
        global_min_c=min(r['C'] for r in rows if r['C'] is not None), quill_RMS_reference=18.375,
        ceilings_below_quill=sum(r['B'] < 18.375 for r in rows),
        max_ceiling_formula_absolute_error=max(formula_errors),
        ceiling_source='Recorded per-trajectory FP64 value, independently checked against the stated formula',
        checkpoint_sources=source_paths, figure_sources=[str(root/'group_quantiles.npz'),
            str(root/'group_curves.npz'), str(root/'summary.json')])
    atomic_json(output/'verification.json', verification)
    print(json.dumps(dict(table_R1=table1, table_R2=table2,
                          verification={k:v for k,v in verification.items() if k not in ('checkpoint_sources','groups')}), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    extract(parser.parse_args().root)
