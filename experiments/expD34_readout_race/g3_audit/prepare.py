"""Recover the 58 original G.3 GD cases without generating new trajectories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np

FIELDS = ('C4', 'C6', 'C10', 'C14', 'tracking_norm', 'M',
          'relative_error', 'target_norm', 'Y2', 'slope_rms', 'coarse_min', 'q')
STUDIES = ('development', 'panel30', 'panel31', 'confirmation', 'widths')
FILES = ('targets.py', 'adam_forces.py', 'effective_feedback_holdout.py',
         'mechanism_persistence_kernel.py', 'population_window.py',
         'population_window_run.py', 'population_concentration.py',
         'population_concentration_analysis.py', 'population_balance_dynamics.py',
         'population_feedback_flow.py', 'population_feedback_budget.py',
         'population_accumulated_audit.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(original, output):
    sys.path.insert(0, str(original))
    from experiments.expD34_readout_race import adam_forces as af
    from experiments.expD34_readout_race import effective_feedback_holdout as holdout
    from experiments.expD34_readout_race import population_concentration as pc
    source = original/'experiments/expD34_readout_race'
    evidence = original/'results/checkpoint_D_optimizers/expD34_readout_race/population_output/evidence'
    output.mkdir(parents=True, exist_ok=True)
    (output/'inputs').mkdir(exist_ok=True)
    cases, sources = [], []
    for study in STUDIES:
        folder = evidence/f'window_{study}_20260925'
        execution = json.loads((folder/'execution.json').read_text())
        for name in FILES:
            expected = execution['inputs_and_code'].get('experiments/expD34_readout_race/'+name)
            if expected is not None:
                assert digest(source/name) == expected, (study, name)
        sources.append(dict(study=study, directory=str(folder),
                            hashes={name: digest(folder/name) for name in
                                    ('states.csv', 'sparse_states.npz', 'facts.json', 'execution.json')}))
        rows = list(csv.DictReader((folder/'states.csv').open()))
        rows = [r for r in rows if r['kind'] == 'gd' and float(r['dt']) == .002
                and int(r['width']) >= 705]
        with np.load(folder/'sparse_states.npz') as states:
            for ci in sorted({int(r['case_index']) for r in rows}):
                rr = sorted((r for r in rows if int(r['case_index']) == ci),
                            key=lambda r: int(r['offset']))
                first = next(r for r in rr if int(r['offset']) == 5000)
                target, width, seed = first['target'], int(first['width']), int(first['seed'])
                cohort = 'wider' if width == 1409 else 'confirmation' if seed == 33 else 'primary'
                run_id = f'{cohort}_{target}_w{width}_s{seed}'
                data = holdout.data if target in holdout.TARGETS else af.data
                x, y, _, scale = data(target)
                assert scale == float(first['target_scale'])
                case = dict(index=len(cases), run_id=run_id, cohort=cohort, study=study,
                            case_index=ci, target=target, width=width, seed=seed,
                            eta=.002, h=float(first['h']), samples=len(x),
                            restart=25000, endpoint=125000,
                            E0=float(first['relative_error'])*float(first['target_norm']),
                            M0=float(first['M']), target_structure=pc.target_structure(x, y),
                            original_directory=str(folder),
                            restart_key=f'case{ci}_gd_5000')
                selected = [r for r in rr if 5000 <= int(r['offset']) <= 105000]
                np.savez_compressed(output/'inputs'/f'{run_id}.npz', x=x, y=y,
                    p0=states[case['restart_key']], p30000=states[f'case{ci}_gd_10000'],
                    p80000=states[f'case{ci}_gd_60000'],
                    steps=np.array([int(r['offset'])-5000 for r in selected]),
                    recorded=np.array([[float(r[k]) for k in FIELDS] for r in selected]),
                    reference_steps=np.array([int(r['offset']) for r in rr if int(r['offset']) <= 5000]),
                    reference_C6=np.array([float(r['C6']) for r in rr if int(r['offset']) <= 5000]))
                case['input_sha256'] = digest(output/'inputs'/f'{run_id}.npz')
                cases.append(case)
    assert len(cases) == len({c['run_id'] for c in cases}) == 58
    assert {g: sum(c['cohort'] == g for c in cases) for g in ('primary', 'confirmation', 'wider')} == dict(primary=46, confirmation=6, wider=6)
    with zipfile.ZipFile(output/'original_source.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(source/name, 'experiments/expD34_readout_race/'+name)
    archive = evidence/'concentration_final_20260925'
    shutil.copyfile(archive/'comparisons.csv', output/'archived_comparisons.csv')
    shutil.copyfile(archive/'facts.json', output/'archived_analysis_facts.json')
    manifest = dict(cases=cases, recorded_fields=FIELDS, sources=sources,
                    original_source=str(source), source_hashes={n: digest(source/n) for n in FILES},
                    source_archive_sha256=digest(output/'original_source.zip'),
                    original_snapshot='4c8cc5a0b201e80d6aff9aa2579a707f3a2ac2a7',
                    interval='states 25000..125000; executed updates 25000..124999',
                    published_thresholds=dict(normalized_rms_ceiling=.25, relative_error_floor=.01))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(cases=len(cases), output=str(output), target_count=len({c['target'] for c in cases}))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.original.resolve(), args.output.resolve())
