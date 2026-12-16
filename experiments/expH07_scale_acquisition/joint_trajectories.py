"""Put losses, scale, direction discovery and readout fitting on common time axes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import analysis, data, run, study
from .trajectory_diagnostics import AGES
from .trajectory_plots import COLORS, LABELS


def build(root):
    root = Path(root)
    directory = root/'trajectory_diagnostics'
    rows = analysis.ready_manifest(root)
    checkpoints = json.loads((root/'analysis/checkpoints.json').read_text())
    indexed = {(a['run_id'], a['step']): a for a in checkpoints}
    focus = [a for a in rows if a['direction'] == 'learned' and a['rate_c'] == .01
             and a['rate_gamma'] in COLORS]
    assert len(focus) == 54
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .2})
    made, alignment_records, inputs = [], [], {}
    metric_handles = [
        ('Train: trailing 2k', 'Validation checkpoints'),
        ('Actual median; 10–90% band', 'Initial-gradient Adam prediction'),
        ('Target subspace', 'Nearest target direction'),
        ('Executed test MSE', 'Detached-refit test MSE'),
    ]
    names = ('Training / validation', 'Slope acquisition', 'Direction discovery',
             'Executed / refit test errors', 'Training readout gap')
    labels = ('MSE', 'Slope magnitude |γ|', 'Fixed-weight squared alignment',
              'Test MSE', 'Executed / refit training MSE')
    with np.load(directory/'curves.npz') as curves:
        for r in data.RS:
            for kappa in data.KAPPAS:
                fig, axs = plt.subplots(5, 4, figsize=(18, 13), layout='constrained', sharex='col')
                for seed in data.SEEDS:
                    cases = [a for a in focus if (a['r'], a['kappa'], a['seed']) == (r, kappa, seed)]
                    for row in cases:
                        rid = row['run_id'];prefix = rid+'_';color = COLORS[row['rate_gamma']]
                        history = [indexed[rid, age] for age in data.REFIT_AGES]
                        weight = curves[prefix+'fixed_final_activity']
                        weight = weight/weight.sum()
                        magnitude = abs(curves[prefix+'gamma'])
                        quantiles = np.array([analysis.weighted_quantiles(g, weight) for g in magnitude])
                        impulse = np.array([analysis.weighted_quantiles(abs(g), weight)[3]
                                            for g in curves[prefix+'impulse']])
                        path = root/'analysis'/(row['group']+'.npz')
                        if row['group'] not in inputs:
                            inputs[row['group']] = run.sha(path)
                        with np.load(path) as archive:
                            alignment = np.stack([archive[rid+f'_t{age}_alignment']**2 for age in data.REFIT_AGES])
                        span = alignment.sum(axis=2)@weight
                        nearest = alignment.max(axis=2)@weight
                        np.testing.assert_allclose(span[-1], history[-1]['activity_subspace_mass'], rtol=1e-12, atol=1e-14)
                        assert np.all(nearest >= 0) and np.all(nearest <= span+1e-14) and np.all(span <= 1+1e-12)
                        if row['rate_gamma'] == 0:
                            np.testing.assert_array_equal(magnitude, np.broadcast_to(magnitude[0], magnitude.shape))
                        alignment_records.append(dict(run_id=rid, ages=data.REFIT_AGES,
                            fixed_final_activity_subspace_mass=span.tolist(),
                            fixed_final_activity_nearest_direction_alignment=nearest.tolist()))
                        train_gap = np.array([a['executed_train_mse']/a['refits'][1]['train_mse'] for a in history])
                        assert np.isfinite(train_gap).all() and np.all(train_gap > 0)
                        for zoom in (0, 1):
                            axes = axs[:, 2*seed+zoom]
                            start = 50000 if zoom else 0
                            train_ages = curves[prefix+'window_ages'];train_take = train_ages >= start
                            val_ages = curves[prefix+'validation_ages'];val_take = val_ages >= start
                            slope_ages = np.array(AGES);slope_take = slope_ages >= start
                            refit_ages = np.array(data.REFIT_AGES);refit_take = refit_ages >= start
                            axes[0].plot(train_ages[train_take], curves[prefix+'train_window'][train_take], color=color, lw=1)
                            axes[0].plot(val_ages[val_take], curves[prefix+'validation'][val_take],
                                         color=color, ls='--', marker='.', ms=2, lw=.7, alpha=.8)
                            axes[1].plot(slope_ages[slope_take], quantiles[slope_take, 3], color=color, lw=1.2)
                            axes[1].fill_between(slope_ages[slope_take], quantiles[slope_take, 1], quantiles[slope_take, 5], color=color, alpha=.09)
                            axes[1].plot(slope_ages[slope_take], impulse[slope_take], color=color, ls='--', lw=.8, alpha=.7)
                            axes[2].plot(refit_ages[refit_take], span[refit_take], color=color, marker='.', ms=3, lw=1.2)
                            axes[2].plot(refit_ages[refit_take], nearest[refit_take], color=color, ls='--', lw=.9)
                            axes[3].plot(refit_ages[refit_take], np.array([a['executed_test_mse'] for a in history])[refit_take],
                                         color=color, marker='.', ms=3, lw=1.2)
                            axes[3].plot(refit_ages[refit_take], np.array([a['refits'][1]['test_mse'] for a in history])[refit_take],
                                         color=color, ls='--', lw=1)
                            axes[4].plot(refit_ages[refit_take], train_gap[refit_take], color=color, marker='.', ms=3, lw=1.1)
                for col in range(4):
                    for i, name in enumerate(names):
                        ax = axs[i, col]
                        ax.set_title(f'{i+1}. {name} · seed {col//2}', fontsize=9)
                        if col == 0:
                            ax.set_ylabel(labels[i])
                        if i in (0, 3, 4):
                            ax.set_yscale('log')
                        if i == 1:
                            ax.set_yscale('symlog', linthresh=.01)
                            ax.set_ylim(bottom=0)
                        if i == 2:
                            ax.set_ylim(-.02, 1.02)
                        if i == 4:
                            ax.axhline(1, color='black', ls=':', lw=.9)
                        if col % 2:
                            ax.set_xlim(50000, 100000)
                            ax.set_xticks([50000, 75000, 100000], ['50k', '75k', '100k'])
                            ax.axvline(90000, color='black', lw=.6, alpha=.2)
                        else:
                            ax.set_xscale('symlog', linthresh=100)
                            ax.set_xlim(0, 100000)
                            ax.set_xticks([0, 100, 1000, 10000, 100000], ['0', '100', '1k', '10k', '100k'])
                            ax.axvline(20000, color='black', lw=.6, alpha=.2)
                    axs[-1, col].set_xlabel('Update · '+('50–100k' if col % 2 else 'full history'))
                for i, pair in enumerate(metric_handles):
                    axs[i, 0].legend(handles=[Line2D([0], [0], color='black', ls=style, label=label)
                                             for style, label in zip(('-', '--'), pair)], fontsize=6.5, loc='best')
                fig.suptitle(f'Learning together · r={r}, κ={kappa:g} · learned directions · readout rate 0.01\n'
                             'Each seed: full history, then 50–100k · slope and direction summaries use fixed terminal-activity weights')
                fig.legend(handles=[Line2D([0], [0], color=COLORS[rate], label=LABELS[rate]) for rate in COLORS],
                           loc='outside lower center', ncol=3)
                name = f'joint_r{r}_k{kappa:g}.png'
                fig.savefig(directory/name, dpi=150, bbox_inches='tight')
                plt.close(fig);made.append(name)
    run.io.write_json(directory/'joint_alignment.json', alignment_records)
    run.io.write_json(directory/'joint_manifest.json', dict(
        source_sha256=run.sha(__file__), source_curves_sha256=run.sha(directory/'curves.npz'),
        checkpoint_analysis_sha256=run.sha(root/'analysis/checkpoints.json'),
        alignment_inputs_sha256=inputs, figures=made, trajectories=len(focus),
        weighting='Fixed normalized terminal activity for both slopes and directions',
        checks='Terminal subspace mass matches original analysis; nearest <= span <= 1; frozen magnitudes unchanged; finite positive train gaps'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    build(parser.parse_args().root)
