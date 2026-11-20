"""Descriptive slope/error associations in the recovered 128-run paired slice.

Run after plot_adam_rms_history.py. All errors use the original training grid.
Temporal correlations use saved states at 30k, 31k, ..., 200k, not every
update. No p-values or causal claims are inferred from these dependent data.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.stats import spearmanr


def rho(x, y):
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert np.ptp(x) > 0 and np.ptp(y) > 0, 'Undefined constant-series correlation'
    return float(spearmanr(x, y).statistic)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    raw = defaultdict(list)
    with (root/'rms_histories.csv').open() as f:
        for r in csv.DictReader(f):
            assert (int(r['width']), int(r['seed']), r['initialization']) == (196, 0, 'default')
            key = (r['optimizer'], float(r['learning_rate']), r['target'])
            raw[key].append([int(r['step']), float(r['rms_slope']),
                             float(r['training_l2re']), float(r['mse'])])
    assert len(raw) == 128
    traces, per_run = {}, []
    for (opt, eta, name), values in sorted(raw.items()):
        v = np.array(sorted(values))
        np.testing.assert_array_equal(v[:, 0], np.arange(0, 200001, 1000))
        assert np.all(np.isfinite(v)) and np.all(v[:, 1:] > 0)
        np.testing.assert_allclose(v[:, 2]**2, v[:, 3], rtol=3e-15, atol=0)
        traces[opt, eta, name] = v
        window = v[v[:, 0] >= 30000]
        per_run.append(dict(optimizer=opt, learning_rate=eta, target=name,
            n_saved_states=len(window), rho_slope_error=rho(window[:, 1], window[:, 2]),
            rho_slope_increment_log_error_reduction=rho(np.diff(window[:, 1]), -np.diff(np.log(window[:, 2]))),
            rms_30k=v[30, 1], rms_100k=v[100, 1], rms_200k=v[200, 1],
            l2re_30k=v[30, 2], l2re_100k=v[100, 2], l2re_200k=v[200, 2],
            mse_200k=v[200, 3], rms_quill_ratio=v[200, 1]/18.375,
            relative_rms_growth_100k_200k=v[200, 1]/v[100, 1]-1,
            l2re_improvement_factor_100k_200k=v[100, 2]/v[200, 2]))
    write_csv(root/'slope_error_per_run.csv', per_run)

    groups, pairs = [], []
    for opt in ('gd', 'adam'):
        for eta in (1e-4, 1e-3):
            rows = [r for r in per_run if r['optimizer'] == opt and r['learning_rate'] == eta]
            assert len(rows) == 32
            s, e, mse, temporal, changes = [np.array([r[k] for r in rows]) for k in
                ('rms_200k', 'l2re_200k', 'mse_200k', 'rho_slope_error',
                 'rho_slope_increment_log_error_reduction')]
            assert rho(s, e) == rho(s, mse)
            groups.append(dict(optimizer=opt, learning_rate=eta, trajectories=32,
                rho_endpoint_slope_error=rho(s, e),
                median_within_run_rho=float(np.median(temporal)),
                negative_within_run_correlations=int(np.sum(temporal < 0)),
                median_increment_correlation=float(np.median(changes)),
                positive_increment_correlations=int(np.sum(changes > 0))))
    names = sorted({k[2] for k in traces})
    assert len(names) == 32
    for eta in (1e-4, 1e-3):
        for name in names:
            gd, adam = traces['gd', eta, name][-1], traces['adam', eta, name][-1]
            pairs.append(dict(target=name, learning_rate=eta, gd_rms=gd[1], adam_rms=adam[1],
                gd_l2re=gd[2], adam_l2re=adam[2], rms_difference=adam[1]-gd[1],
                error_improvement_factor=gd[2]/adam[2]))
    write_csv(root/'slope_error_correlations.csv', groups)
    write_csv(root/'slope_error_pairs.csv', pairs)
    summary = dict(trajectories=128, paired_comparisons=64, targets=32, width=196,
        seed=0, initialization='default', horizon=200000, temporal_interval=[30000, 200000],
        stored_interval=1000, missing_or_nonfinite=0, undefined_correlations=0,
        error='Training relative L2 error; unit training RMS implies L2RE^2 = MSE = 2L.',
        associations=groups, larger_adam_slopes=int(sum(r['rms_difference'] > 0 for r in pairs)),
        lower_adam_error=int(sum(r['error_improvement_factor'] > 1 for r in pairs)),
        paired_median_error_improvement={str(eta):float(np.median([r['error_improvement_factor']
            for r in pairs if r['learning_rate'] == eta])) for eta in (1e-4, 1e-3)},
        limitations='Descriptive fixed-cohort correlations; temporal dependence and joint training prevent causal attribution.')
    (root/'slope_error_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')

    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'savefig.dpi':200})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True, layout='constrained')
    for ax, eta in zip(axes, (1e-4, 1e-3)):
        for opt, color in [('gd', '#1676B5'), ('adam', '#D88A08')]:
            v = np.array([traces[opt, eta, name][-1] for name in names])
            ax.scatter(v[:, 1], v[:, 2], s=32, alpha=.85, color=color,
                       label='GD' if opt == 'gd' else 'Adam')
        for name in ('gauss_narrow', 'runge400'):
            v = traces['adam', eta, name][-1]
            ax.annotate(name, (v[1], v[2]), xytext=(-7, 10), textcoords='offset points',
                        ha='right', fontsize=8)
        ax.set_yscale('log')
        ax.set_xlabel('RMS slope at 200k')
        ax.set_title(r'$\eta=10^{%d}$' % round(np.log10(eta)))
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Training L2 relative error at 200k')
    axes[0].legend(frameon=False)
    fig.savefig(root/'slope_error_scatter.png')
    plt.close(fig)

    # Illustrations chosen after inspection: two largest slopes at eta=1e-4,
    # followed by a Runge example with little late slope growth.
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey='row', layout='constrained')
    for j, name in enumerate(('gauss_narrow', 'runge400', 'runge')):
        for eta, color in [(1e-4, '#9853AA'), (1e-3, '#D88A08')]:
            v = traces['adam', eta, name]
            label = r'$\eta=10^{%d}$' % round(np.log10(eta))
            axes[0, j].plot(v[:, 0], v[:, 1], color=color, lw=1.8, label=label)
            axes[1, j].semilogy(v[:, 0], v[:, 2], color=color, lw=1.3)
        axes[0, j].set_title(name)
        axes[1, j].set_xlabel('Completed Adam updates')
        for ax in axes[:, j]:
            ax.set_xlim(0, 200000)
            ax.set_xticks([0, 100000, 200000])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value/1000:g}k'))
            ax.grid(alpha=.18)
            ax.axvline(30000, color='#aaaaaa', alpha=.3, lw=.8)
    axes[0, 0].set_ylabel('RMS slope across neurons')
    axes[1, 0].set_ylabel('Training L2 relative error')
    axes[0, 0].legend(frameon=False)
    fig.savefig(root/'adam_slope_error_examples.png')
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
