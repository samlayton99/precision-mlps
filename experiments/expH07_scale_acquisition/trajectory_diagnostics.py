"""Saved-trajectory audit: training horizon, first-gradient drift, and late motion."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import analysis, data, kernel, run, study

AGES = (0, 1, 10, 100, *range(1000, 100001, 1000))
INTERVALS = ((0,100), (100,1000), (1000,20000), (20000,50000),
             (50000,100000), (90000,100000), (95000,100000))


def initial_impulse(gamma, gradient, rate, ages=AGES):
    """Algebraic Adam response to the actual first gradient and zeros thereafter.

    This is an optimizer impulse reference, not a counterfactual model fit.
    The actual epsilon and bias corrections are retained. At update 2000 the
    first moment's remaining multiplier is below 4e-92; later sums are fixed.
    """
    current = gamma.copy()
    m, v = np.zeros_like(gamma), np.zeros_like(gamma)
    states = {0: current.copy()}
    for age in range(1, min(max(ages), 2000)+1):
        supplied = gradient if age == 1 else 0.
        m = .9*m+.1*supplied
        v = .999*v+.001*supplied*supplied
        current -= rate * (m/(1-.9**age))/(np.sqrt(v/(1-.999**age))+kernel.EPSILON)
        if age in ages:
            states[age] = current.copy()
    return np.stack([states[t] if t <= 2000 else current for t in ages])


def audit(root):
    root = Path(root)
    rows = analysis.ready_manifest(root)
    checkpoints = json.loads((root/'analysis/checkpoints.json').read_text())
    indexed = {(a['run_id'],a['step']):a for a in checkpoints}
    directory = root/'trajectory_diagnostics'
    directory.mkdir(exist_ok=True)
    records, provenance, curves = [], {}, {}
    max_first_step_error = 0.
    for cases in study.groups(rows):
        group = cases[0]['group'];folder = root/study.RUN/group
        provenance[group] = {'trace': run.sha(folder/'trace.npz'),
                             'validation': run.sha(folder/'validation.json'), 'states': {}}
        with np.load(folder/'trace.npz') as archive:
            trace = archive['values']
            assert tuple(archive['columns']) == kernel.TRACE
        validation = json.loads((folder/'validation.json').read_text())
        val_ages = np.array([x['step'] for x in validation])
        val = np.array([x['mse'] for x in validation])
        assert np.isfinite(trace).all() and np.isfinite(val).all()
        states = {}
        for age in AGES:
            path = folder/f'step_{age:06d}.pkl'
            state = run.read(path)
            assert np.all(state['step'] == age)
            states[age] = state['params']
            if age == 0:
                initial_gradient = state['gradient']['gamma']
            provenance[group]['states'][str(age)] = run.sha(path)
        with np.load(root/'analysis'/(group+'.npz')) as archive:
            weights = {row['run_id']: archive[row['run_id']+'_t100000_activity'] for row in cases}
        arrays = np.stack([states[age]['gamma'] for age in AGES])
        grad_index = kernel.TRACE.index('gamma_gradient_rms')
        for index,row in enumerate(cases):
            rid = row['run_id'];rate = row['rate_gamma'];weight = weights[rid]
            prefix = rid+'_';gamma = arrays[:,index]
            impulse = initial_impulse(gamma[0],initial_gradient[index],rate)
            error = float(np.max(abs(impulse[1]-gamma[1])))
            max_first_step_error = max(max_first_step_error,error)
            np.testing.assert_allclose(impulse[1],gamma[1],rtol=1e-13,atol=1e-14)
            windows = []
            # Use only regular 1k validation snapshots, avoiding oversampling the
            # additional final-ten scoring checkpoints in these post-hoc windows.
            for start,end in ((10000,20000),(40000,50000),(50000,60000),
                              (80000,90000),(90000,100000)):
                take = (val_ages > start)&(val_ages <= end)&(val_ages%1000 == 0)
                assert take.sum() == 10
                windows.append(dict(start=start,end=end,train_mean=float(trace[start:end,index,0].mean()),
                    train_at_validation_ages=float(trace[val_ages[take]-1,index,0].mean()),
                    validation_mean=float(val[take,index].mean()),
                    validation_median=float(np.median(val[take,index])),
                    validation_min=float(val[take,index].min()),validation_max=float(val[take,index].max())))
            motion = []
            for start,end in INTERVALS:
                a,b = [{k:v[index] for k,v in states[t].items()} for t in (start,end)]
                item = analysis.motion(a,b,trace[:,index],start,end)
                magnitude_change = abs(b['gamma'])-abs(a['gamma'])
                threshold = .1*np.maximum(abs(a['gamma']),1e-6)
                item.update(fixed_final_activity_abs_slope_change_quantiles=analysis.weighted_quantiles(abs(magnitude_change),weight),
                    fixed_final_activity_slope_increase_fraction=float(weight @ (magnitude_change > threshold)/weight.sum()),
                    fixed_final_activity_slope_decrease_fraction=float(weight @ (magnitude_change < -threshold)/weight.sum()),
                    count_slope_change_fraction=float(np.mean(abs(magnitude_change)>threshold)),
                    fixed_final_activity_center_change_quantiles=analysis.weighted_quantiles(abs(b['centers']-a['centers']),weight))
                angle=np.arccos(np.clip(abs(np.sum(a['u']*b['u'],axis=1)),0,1))
                item['fixed_final_activity_line_angle_quantiles']=analysis.weighted_quantiles(angle,weight)
                motion.append(item)
            first100 = float(trace[:100,index,1].sum());total=float(trace[:,index,1].sum())
            full_history=[indexed[rid,age] for age in data.REFIT_AGES]
            refit_progress=[]
            for start,end in ((1000,20000),(20000,100000),(50000,100000),(90000,100000)):
                a,b = indexed[rid,start],indexed[rid,end]
                refit_progress.append(dict(start=start,end=end,
                    train_refit_improvement=[x['train_mse']/y['train_mse'] for x,y in zip(a['refits'],b['refits'])],
                    test_refit_improvement=[x['test_mse']/y['test_mse'] for x,y in zip(a['refits'],b['refits'])]))
            end = full_history[-1]
            record={**row,'windows':windows,'motion':motion,'refit_progress':refit_progress,
                    'initial100_slope_path_fraction':first100/total if total else None,
                    'after20000_slope_path_fraction':float(trace[20000:,index,1].sum()/total) if total else None,
                    'first_gradient_rms':float(np.sqrt(np.mean(initial_gradient[index]**2))),
                    'post_first_gradient_rms_ratio':float(trace[1,index,grad_index]/trace[0,index,grad_index]) if rate else None,
                    'terminal_train_executed_over_refit':end['executed_train_mse']/end['refits'][1]['train_mse'],
                    'terminal_test_executed_over_refit':end['executed_test_mse']/end['refits'][1]['test_mse'],
                    'impulse_reference':[]}
            for age in (1,10,100,1000,20000,50000,100000):
                j=AGES.index(age)
                actual=gamma[j];predicted=impulse[j]
                delta=actual-gamma[0]
                record['impulse_reference'].append(dict(step=age,
                    actual_magnitude_quantiles=np.quantile(abs(actual),analysis.QUANTILES).tolist(),
                    predicted_magnitude_quantiles=np.quantile(abs(predicted),analysis.QUANTILES).tolist(),
                    fixed_final_activity_actual_quantiles=analysis.weighted_quantiles(abs(actual),weight),
                    fixed_final_activity_predicted_quantiles=analysis.weighted_quantiles(abs(predicted),weight),
                    vector_error_rms=float(np.sqrt(np.mean((actual-predicted)**2))),
                    vector_error_over_observed_displacement=float(np.linalg.norm(actual-predicted)/np.linalg.norm(delta)) if rate and np.linalg.norm(delta) else None))
            records.append(record)
            loss=trace[:,index,0];cumulative=np.r_[0.,np.cumsum(loss)]
            window_ages=np.arange(2000,100001,200)
            curves[prefix+'window_ages']=window_ages
            curves[prefix+'train_window']=(cumulative[window_ages]-cumulative[window_ages-2000])/2000
            curves[prefix+'validation_ages']=val_ages
            curves[prefix+'validation']=val[:,index]
            curves[prefix+'train_at_validation']=np.r_[indexed[rid,0]['executed_train_mse'],trace[val_ages[1:]-1,index,0]]
            curves[prefix+'gamma']=gamma
            curves[prefix+'impulse']=impulse
            curves[prefix+'fixed_final_activity']=weight
            curves[prefix+'slope_gradient_ages']=np.r_[np.arange(1,101),np.arange(200,100001,200)]
            curves[prefix+'slope_gradient_rms']=trace[curves[prefix+'slope_gradient_ages']-1,index,grad_index]
        assert run.sha(folder/'trace.npz') == provenance[group]['trace']
        assert run.sha(folder/'validation.json') == provenance[group]['validation']
        for age in AGES:
            assert run.sha(folder/f'step_{age:06d}.pkl') == provenance[group]['states'][str(age)]
        print(group,flush=True)
    run.io.write_json(directory/'records.json',records)
    run.io.write_json(directory/'verification.json',dict(posthoc=True,trajectories=len(records),
        source_sha256=run.sha(__file__),checkpoint_analysis_sha256=run.sha(root/'analysis/checkpoints.json'),
        source_states_unchanged=True,max_first_step_impulse_error=max_first_step_error,
        impulse_tail_truncated_at=2000,ages=list(AGES),intervals=INTERVALS,
        weighting='Fixed terminal test activity; same neuron identities at every age',
        provenance=provenance))
    np.savez_compressed(directory/'curves.npz',**curves)
    print(json.dumps(dict(trajectories=len(records),max_first_step_impulse_error=max_first_step_error)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=study.ROOT)
    audit(parser.parse_args().root)
