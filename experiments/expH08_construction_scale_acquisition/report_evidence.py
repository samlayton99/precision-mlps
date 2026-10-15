"""Post-hoc numerical summaries for the H08 report; produces no report prose."""
import json
from pathlib import Path
import numpy as np

from experiments.expH08_construction_scale_acquisition import analysis, run, study

root = study.ROOT
endpoints = json.loads((root/'analysis/endpoints.json').read_text())
records = json.loads((root/'analysis/checkpoints.json').read_text())
cp = {(r['run_id'],r['step']):r for r in records}

def primary(record):
    return next(f for f in record['refits'] if f['cutoff']==1e-12)

def stats(values):
    v = np.asarray(values)
    return dict(count=len(v),below_one=int((v<1).sum()),minimum=float(v.min()),
                median=float(np.median(v)),maximum=float(v.max()))

cases = []
for group in dict.fromkeys(e['group'] for e in endpoints):
    with np.load(root/'analysis'/(group+'.npz')) as a:
        for e in [e for e in endpoints if e['group']==group]:
            p = e['run_id']+'_'
            w = a[p+'terminal_activity']; w = w/w.sum()
            ages = a[p+'state_ages']
            gamma = a[p+'gamma_history']
            snapshots = []
            for age in (100,1000,20000,50000,100000):
                r = cp[e['run_id'],age]; fit = primary(r)
                align = a[p+f't{age}_alignment']**2
                snapshots.append(dict(step=age,executed_train=r['executed_train_mse'],
                    executed_test=r['executed_test_mse'],refit_train=fit['train_mse'],
                    refit_test=fit['test_mse'],rank=fit['rank'],coefficient_l2=fit['coefficient_l2'],
                    fixed_activity_lambda_quantiles=analysis.weighted_quantiles(
                        abs(gamma[np.flatnonzero(ages==age)[0]])*a['h_ref'],w),
                    fixed_activity_subspace=float(w@align.sum(axis=1)),
                    fixed_activity_nearest=float(w@align.max(axis=1))))
            final = cp[e['run_id'],100000]
            before = cp[e['run_id'],50000]
            windows = {x['start']:x for x in e['windows']}
            row = {k:e[k] for k in ('run_id','stage','target','direction','seed','width','setting','h_policy')}
            row.update(test_late_mean=e['test_late_mean'],test_late_block_means=e['test_late_block_means'],
                snapshots=snapshots,late_50k_100k=next(x for x in e['motion'] if x['start']==50000),
                late_90k_100k=next(x for x in e['motion'] if x['start']==90000),
                executed_100k_over_50k=final['executed_test_mse']/before['executed_test_mse'],
                train_100k_over_50k=final['executed_train_mse']/before['executed_train_mse'],
                refit_100k_over_50k=primary(final)['test_mse']/primary(before)['test_mse'],
                refit_train_100k_over_50k=primary(final)['train_mse']/primary(before)['train_mse'],
                train_window_90k_over_80k=windows[90000]['train_mean']/windows[80000]['train_mean'],
                validation_window_90k_over_80k=windows[90000]['validation_mean']/windows[80000]['validation_mean'],
                final_train_gap=final['executed_train_mse']/primary(final)['train_mse'],
                final_test_gap=final['executed_test_mse']/primary(final)['test_mse'],
                refit_cutoff_test_ratio=max(f['test_mse'] for f in final['refits'])/min(f['test_mse'] for f in final['refits']),
                final_tail=final['tail'],final_mode_errors=final['relative_mode_error'],
                final_basis_remainder=final['basis_remainder_mse'],
                final_trace_means=windows[90000]['trace_means'])
            if 'reference_refits' in final:
                row['reference_over_unscaled_test'] = final['reference_refits'][1]['test_mse']/primary(final)['test_mse']
            cases.append(row)

def matched(row,**changes):
    identity = {k:row[k] for k in ('stage','target','direction','seed','width','setting','h_policy')}
    identity.update(changes)
    return next(c for c in cases if all(c[k]==v for k,v in identity.items()))

pairs = []
for c in cases:
    comparisons = []
    if c['setting']=='h_inv_h': comparisons.append(('h_over_sqrt',dict(setting='sqrt_h_inv_h')))
    if c['stage']=='main' and c['setting'] in study.CONSTRUCTION:
        comparisons.extend([('construction_over_equal',dict(setting='equal')),
                            ('construction_over_frozen',dict(setting='frozen'))])
    if c['stage']=='width': comparisons.append(('width_1024_over_512',dict(stage='main',width=512)))
    if c['stage']=='local' and c['h_policy']=='local':
        comparisons.append(('local_over_global',dict(h_policy='global')))
    if c['stage'] in ('main','width') and c['direction']=='learned':
        comparisons.append(('learned_over_oracle',dict(direction='oracle')))
    for name,changes in comparisons:
        b=matched(c,**changes)
        pairs.append(dict(comparison=name,run_id=c['run_id'],reference_run_id=b['run_id'],
            **{k:c[k] for k in ('stage','target','seed','direction','setting')},
            executed_ratio=c['test_late_mean']/b['test_late_mean'],
            refit_ratio=c['snapshots'][-1]['refit_test']/b['snapshots'][-1]['refit_test']))

summary=[]
for key in dict.fromkeys((p['comparison'],p['stage'],p['direction'],p['setting']) for p in pairs):
    group=[p for p in pairs if (p['comparison'],p['stage'],p['direction'],p['setting'])==key]
    summary.append(dict(zip(('comparison','stage','direction','setting'),key),
        executed=stats([p['executed_ratio'] for p in group]),refit=stats([p['refit_ratio'] for p in group])))

output=dict(provenance=dict(source_sha256=run.sha(__file__),
    endpoints_sha256=run.sha(root/'analysis/endpoints.json'),
    checkpoints_sha256=run.sha(root/'analysis/checkpoints.json'),
    role='Post-hoc arithmetic summaries; no training, model selection, or report generation'),
    cases=cases,pairs=pairs,summaries=summary)
run.io.write_json(root/'analysis/report_evidence.json',output)
print(json.dumps(summary,indent=2))
