from collections import Counter
import json

from experiments.adam_ssbroyden_baselines.bfgs_pilot import control_specs, screen_specs, transfer_specs
from experiments.adam_ssbroyden_baselines.campaign_run import configuration
from experiments.adam_ssbroyden_baselines.campaign_study import manifest


def test_pilot_is_84_distinct_development_trajectories_with_matched_controls(tmp_path):
    screen = screen_specs()
    assert len(screen) == 48 and {row['seed'] for row in screen} == {0}
    assert Counter(row['label'] for row in screen) == dict.fromkeys({row['label'] for row in screen},6)
    screen_path = manifest(screen,tmp_path,'screen',rung=30000)
    selected=['bfgs-log','bfgs-identity']
    transfer=transfer_specs(tmp_path,selected)
    assert len(transfer)==12 and {row['seed'] for row in transfer}=={1}
    transfer_path=manifest(transfer,tmp_path,'transfer',rung=30000)
    original=json.loads(screen_path.read_text())['tasks']
    finalists=[task for task in original if any(label+'-n' in task['output'] for label in selected)]
    finalists+=json.loads(transfer_path.read_text())['tasks']
    (tmp_path/'finalists.json').write_text(json.dumps(dict(tasks=finalists)))
    controls=control_specs(tmp_path,'bfgs-log')
    assert len(controls)==24 and Counter(c['method'] for c in controls)==dict(ssbroyden=12,lbfgs=12)
    rows=[configuration(row) for row in screen+transfer+controls]
    assert len({(row['target'],row['width'],row['seed'],row['label']) for row in rows})==84
    assert all(row['cap']==30000 and row['samples']==4096 and row['validation_samples']==8192 for row in rows)
    assert all(row['seed'] in (0,1) and row['stage']=='development' for row in rows)
    for candidate in controls:
        baseline=next(row for row in rows if row['method']=='bfgs' and row['label']=='bfgs-log'
                      and all(row[k]==candidate[k] for k in ('target','width','seed')))
        for key in ('objective','evaluation','warmup','warmup_updates','recovery'):
            assert candidate[key]==baseline[key]
        assert candidate['search']['curvature']==baseline['search']['curvature']
        assert candidate['search']['line_search']==baseline['search']['line_search']
