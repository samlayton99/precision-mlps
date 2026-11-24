"""Inspect the 64 saved 200k networks and reconstruct their SVD readouts.

The original Modal measurements remain authoritative. Local reconstructions
save actual coefficients, parameter distributions, and dense-grid checks on
four explicitly identified targets. No optimization trajectories are run.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

from adam_slope_force_probe import fields


EXAMPLES = ('sine', 'runge', 'gauss_narrow', 'sine32')


def raw_target(name, x):
    # Exact definitions recovered from targets.py and gamma_budget.py at
    # c35ec6e44c5b1b39191dbdb4c8ed9c38bb4943a9. Verify against saved arrays.
    if name == 'sine':
        return np.sin(2*np.pi*x)
    if name == 'runge':
        return 1/(1+25*x*x)
    if name == 'gauss_narrow':
        return np.exp(-((x-.42)/.03)**2)
    if name == 'sine32':
        return np.sin(32*np.pi*x)
    raise ValueError(name)


def predictions(p, x):
    gamma, bias, a = p[:-1].reshape(3, -1)
    return np.concatenate([np.tanh(xx[:, None]*gamma+bias)@a+p[-1]
                           for xx in np.array_split(x, max(1, len(x)//1024))])


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(archive, output):
    manifest = json.loads((archive/'adam/manifest.json').read_text())
    with np.load(archive/'gd/inputs.npz') as z:
        x, yy = z['x'], z['y']
    np.testing.assert_array_equal(x, -1+2*(np.arange(1024)+.5)/1024)
    with (output/'forces.csv').open() as f:
        original = {(r['target'], float(r['eta'])): r for r in csv.DictReader(f)
                    if int(r['step']) == 200000 and float(r['cutoff']) == 1e-12}
    rows, dense, parameters, shown = [], [], {}, {}
    with threadpool_limits(limits=1):
        for offset in (0, 16, 32, 48):
            with np.load(archive/'adam'/f'batch_{offset:04d}'/'step_0200000.npz') as z:
                np.testing.assert_array_equal(z['state_count'], 200000)
                for i, (case, p) in enumerate(zip(manifest['cases'][offset:offset+16], z['state_p'])):
                    y = yy[case['target_index']]
                    key = case['target'], case['eta']
                    old = original[key]
                    phi, r, _ = fields(p, x, y)
                    np.testing.assert_allclose(np.mean(r*r), float(old['training_mse']), rtol=1e-9, atol=0)
                    u, s, vh = svd(phi, full_matrices=False)
                    keep = s > 1e-12*s[0]
                    coefficients = vh[keep].T@((u[:, keep].T@y)/s[keep])
                    refit = np.r_[p[:392], coefficients]
                    np.testing.assert_array_equal(refit[:392], p[:392])
                    prediction = phi@coefficients
                    mse = float(np.mean((prediction-y)**2))
                    assert np.isfinite(mse)
                    trained_coefficients = p[392:]
                    cancellation = lambda a: float(np.sqrt(np.mean((np.abs(phi)@np.abs(a))**2))/
                                                     np.sqrt(np.mean((phi@a)**2)))
                    gamma = p[:196]
                    centers = -p[196:392]/gamma
                    sharp = np.abs(gamma) > 10  # Descriptive subset, not a success criterion.
                    row = dict(target=case['target'], eta=case['eta'], seed=case['seed'], step=200000,
                        trained_l2re=np.sqrt(float(old['training_mse'])),
                        modal_refit_l2re=np.sqrt(float(old['refit_mse'])),
                        paired_l2re_improvement=np.sqrt(float(old['training_mse'])/float(old['refit_mse'])),
                        local_refit_l2re=np.sqrt(mse),
                        local_to_modal_refit_l2re=np.sqrt(mse/float(old['refit_mse'])),
                        rms_slope=float(np.sqrt(np.mean(gamma**2))),
                        median_abs_slope=float(np.median(np.abs(gamma))),
                        max_abs_slope=float(np.max(np.abs(gamma))),
                        centers_in_training_interval=int(np.sum(np.abs(centers) <= 1)),
                        slopes_abs_above10=int(np.sum(sharp)),
                        median_center_for_slopes_abs_above10=float(np.median(centers[sharp])) if np.any(sharp) else None,
                        trained_readout_l1=float(np.sum(np.abs(trained_coefficients))),
                        modal_refit_readout_l1=float(old['coefficient_l1']),
                        local_refit_readout_l1=float(np.sum(np.abs(coefficients))),
                        trained_cancellation_ratio=cancellation(trained_coefficients),
                        local_refit_cancellation_ratio=cancellation(coefficients),
                        retained_rank=int(np.sum(keep)))
                    rows.append(row)
                    parameters[f'case_{offset+i:04d}_trained'] = p
                    parameters[f'case_{offset+i:04d}_refit'] = refit
                    if case['target'] in EXAMPLES:
                        np.testing.assert_allclose(raw_target(case['target'], x)/case['normalizer'],
                                                   y, rtol=1e-14, atol=1e-14)
                        xd = -1+2*(np.arange(32768)+.5)/32768
                        yd = raw_target(case['target'], xd)/case['normalizer']
                        target_norm = np.sqrt(np.mean(yd**2))
                        qd, qfit = predictions(p, xd), predictions(refit, xd)
                        dense.append(dict(target=case['target'], eta=case['eta'], samples=len(xd),
                            trained_dense_l2re=float(np.sqrt(np.mean((qd-yd)**2))/target_norm),
                            refit_dense_l2re=float(np.sqrt(np.mean((qfit-yd)**2))/target_norm),
                            refit_dense_to_training_l2re=float(np.sqrt(np.mean((qfit-yd)**2))/target_norm/np.sqrt(mse)),
                            trained_linf_error=float(np.max(np.abs(qd-yd))),
                            refit_linf_error=float(np.max(np.abs(qfit-yd)))))
                        shown[key] = (p.copy(), refit)
    assert len(rows) == len(original) == 64 and len(dense) == 8
    write_csv(output/'endpoint_readout_inspection.csv', rows)
    write_csv(output/'dense_grid_checks.csv', dense)
    np.savez_compressed(output/'endpoint_parameter_inspection.npz', **parameters)
    summary = []
    for eta in (1e-4, 1e-3):
        cohort = [r for r in rows if r['eta'] == eta]
        summary.append(dict(eta=eta, count=len(cohort), **{
            'median_'+key: float(np.median([r[key] for r in cohort])) for key in
            ('trained_l2re', 'modal_refit_l2re', 'paired_l2re_improvement',
             'trained_readout_l1', 'modal_refit_readout_l1', 'rms_slope',
             'trained_cancellation_ratio', 'local_refit_cancellation_ratio')},
            improvement_above_100=int(sum(r['paired_l2re_improvement'] > 100 for r in cohort))))
    result = dict(groups=summary, dense_checks=dense,
                  numpy=np.__version__, scipy=scipy.__version__, cutoff=1e-12,
                  local_to_modal_refit_l2re_range=[min(r['local_to_modal_refit_l2re'] for r in rows),
                                                 max(r['local_to_modal_refit_l2re'] for r in rows)])
    (output/'readout_inspection_summary.json').write_text(json.dumps(result, indent=2)+'\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), layout='constrained')
    rank = np.arange(1, 197)
    for col, name in enumerate(EXAMPLES):
        for eta, color, label in ((1e-4, '#9853AA', r'$\eta=10^{-4}$'),
                                  (1e-3, '#D88A08', r'$\eta=10^{-3}$')):
            trained, refit = shown[name, eta]
            axes[0, col].plot(rank, np.sort(np.abs(trained[:196])), color=color, label=label)
            axes[1, col].plot(rank, np.sort(np.abs(trained[392:-1])), color=color, label=label+' trained')
            axes[1, col].plot(rank, np.sort(np.abs(refit[392:-1])), color=color, ls='--', label=label+' refitted')
        axes[0, col].axhline(18.375, color='gray', lw=1, ls=':', label='QUILL common slope')
        axes[0, col].set_title(name)
        axes[0, col].set_ylim(bottom=0)
        axes[0, col].set_ylabel('Absolute neuron slope')
        axes[1, col].set_ylabel('Absolute readout weight')
        axes[1, col].set_yscale('log')
        for ax in axes[:, col]:
            ax.set_xlabel('Neuron rank (sorted separately)')
            ax.grid(alpha=.15)
            ax.set_xlim(1, 196)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.savefig(output/'learned_and_refitted_parameters.png', dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('output/diagnostics/adam_rms_curves'))
    parser.add_argument('--output', type=Path, default=Path('output/diagnostics/adam_slope_force'))
    args = parser.parse_args()
    main(args.archive, args.output)
