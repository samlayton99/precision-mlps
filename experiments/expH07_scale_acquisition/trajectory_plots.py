"""Training/validation histories and initial-gradient Adam impulse comparisons."""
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

COLORS = {0.: '#737373', .01: '#2878b5', .1: '#df7a19'}
LABELS = {0.: 'Frozen slopes', .01: 'Slope rate 0.01', .1: 'Slope rate 0.1'}


def build(root):
    root = Path(root)
    directory = root/'trajectory_diagnostics'
    rows = json.loads((directory/'records.json').read_text())
    with np.load(directory/'curves.npz') as archive:
        curves = {key: archive[key] for key in archive.files}
    made = []
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .18})

    def save(fig, name):
        fig.savefig(directory/name, dpi=140, bbox_inches='tight')
        plt.close(fig)
        made.append(name)

    def loss_lines(ax, row, color):
        prefix = row['run_id']+'_'
        ax.plot(curves[prefix+'window_ages'], curves[prefix+'train_window'],
                color=color, lw=1.1)
        ax.plot(curves[prefix+'validation_ages'], curves[prefix+'validation'],
                color=color, lw=.6, ls='--', marker='.', ms=2.5, alpha=.8)
        ax.set(yscale='log', xlabel='Update', ylabel='MSE')

    loss_handles = [Line2D([0], [0], color='black', label='Train: trailing 2k mean'),
                    Line2D([0], [0], color='black', ls='--', marker='.',
                           label='Validation: saved checkpoints')]
    rate_handles = [Line2D([0], [0], color=COLORS[rate], label=LABELS[rate]) for rate in COLORS]
    focus = [row for row in rows if row['rate_c'] == .01 and row['rate_gamma'] in COLORS]

    for direction in study.DIRECTIONS:
        for r in data.RS:
            fig, axs = plt.subplots(4, 3, figsize=(15, 12), layout='constrained')
            for seed in data.SEEDS:
                for j, kappa in enumerate(data.KAPPAS):
                    cases = [a for a in focus if (a['direction'], a['r'], a['kappa'], a['seed'])
                             == (direction, r, kappa, seed)]
                    for zoom in (0, 1):
                        ax = axs[2*seed+zoom, j]
                        for row in cases:
                            loss_lines(ax, row, COLORS[row['rate_gamma']])
                        if zoom:
                            ax.set_xlim(50000, 100000)
                            ax.set_xticks(range(50000, 100001, 10000), ['50k', '60k', '70k', '80k', '90k', '100k'])
                        else:
                            ax.set_xscale('symlog', linthresh=1000)
                            ax.set_xlim(0, 100000)
                            ax.set_xticks([0, 1000, 10000, 100000], ['0', '1k', '10k', '100k'])
                        ax.set_title(f'κ={kappa:g} · seed {seed} · '+('50–100k' if zoom else '0–100k'))
            fig.suptitle(f'{direction.capitalize()} directions · r={r} · readout rate 0.01\n'
                         'Validation retains individual spikes; training averages all updates')
            fig.legend(handles=rate_handles+loss_handles, loc='outside lower center', ncol=3)
            save(fig, f'loss_r{r}_{direction}.png')

    # Preserve the slower discovery cells when assessing whether 100k was enough.
    for direction in study.DIRECTIONS:
        for seed in data.SEEDS:
            fig, axs = plt.subplots(3, 5, figsize=(18, 9), layout='constrained')
            for row in rows:
                if (row['stage'], row['direction'], row['seed']) != ('discovery', direction, seed):
                    continue
                ax = axs[study.READOUT_RATES.index(row['rate_c']), study.SLOPE_RATES.index(row['rate_gamma'])]
                loss_lines(ax, row, '#2878b5')
                ax.set_xscale('symlog', linthresh=1000)
                ax.set_xlim(0, 100000)
                ax.set_xticks([0, 1000, 10000, 100000], ['0', '1k', '10k', '100k'])
                ax.set_title(f"Readout {row['rate_c']:g} · slope {row['rate_gamma']:g}")
            fig.suptitle(f'Discovery target r=2, κ=1 · {direction} directions · seed {seed}')
            fig.legend(handles=loss_handles, loc='outside lower center', ncol=2)
            save(fig, f'discovery_loss_{direction}_s{seed}.png')

    for r in data.RS:
        fig, axs = plt.subplots(4, 3, figsize=(15, 12), layout='constrained', sharey=True)
        largest = 0.
        for seed in data.SEEDS:
            for j, kappa in enumerate(data.KAPPAS):
                for i, rate in enumerate((.01, .1)):
                    row = next(a for a in focus if (a['direction'], a['r'], a['kappa'], a['seed'], a['rate_gamma'])
                               == ('learned', r, kappa, seed, rate))
                    ax = axs[2*seed+i, j];prefix = row['run_id']+'_'
                    gamma = abs(curves[prefix+'gamma']);weight = curves[prefix+'fixed_final_activity']
                    largest = max(largest, float(gamma.max()))
                    actual = np.array([analysis.weighted_quantiles(g, weight) for g in gamma])
                    predicted = np.array([analysis.weighted_quantiles(abs(g), weight)
                                          for g in curves[prefix+'impulse']])
                    ax.plot(AGES, gamma, color='gray', alpha=.065, lw=.5)
                    ax.fill_between(AGES, actual[:, 1], actual[:, 5], color=COLORS[rate], alpha=.14)
                    ax.plot(AGES, actual[:, 3], color=COLORS[rate], lw=1.8)
                    ax.fill_between(AGES, predicted[:, 1], predicted[:, 5], color='#a12775', alpha=.08)
                    ax.plot(AGES, predicted[:, 3], color='#a12775', ls='--', lw=1.4)
                    ax.set_xscale('symlog', linthresh=100)
                    ax.set_yscale('symlog', linthresh=.01)
                    ax.set(xlim=(0, 100000), xlabel='Update', ylabel='Slope magnitude |γ|',
                           title=f'κ={kappa:g} · seed {seed} · slope rate {rate:g}')
                    ax.set_xticks([0, 100, 1000, 10000, 100000], ['0', '100', '1k', '10k', '100k'])
        axs[0, 0].set_ylim(0, largest*1.1)
        fig.suptitle(f'Learned directions · r={r} · readout rate 0.01\n'
                     'Same neuron identities and fixed terminal-activity weights at every age')
        fig.legend(handles=[Line2D([0], [0], color='gray', alpha=.5, label='512 individual magnitudes'),
                            Line2D([0], [0], color='#df7a19', label='Actual: weighted median, 10–90% band'),
                            Line2D([0], [0], color='#a12775', ls='--', label='First gradient only: median, 10–90% band')],
                   loc='outside lower center', ncol=2)
        save(fig, f'slope_impulse_r{r}.png')

    fig, axs = plt.subplots(2, 2, figsize=(13, 7), layout='constrained')
    for i, split in enumerate(('train', 'test')):
        for seed in data.SEEDS:
            ax = axs[i, seed];values = np.full((3, 5), np.nan)
            for row in rows:
                if (row['stage'], row['direction'], row['seed']) == ('discovery', 'learned', seed):
                    values[study.READOUT_RATES.index(row['rate_c']), study.SLOPE_RATES.index(row['rate_gamma'])] = row[f'terminal_{split}_executed_over_refit']
            im = ax.imshow(np.log10(values), vmin=-.5, vmax=.5, cmap='RdBu_r', aspect='auto')
            for index in np.ndindex(values.shape):
                ax.text(index[1], index[0], f'{values[index]:.3g}', ha='center', va='center', fontsize=9)
            ax.set_xticks(range(5), ['Frozen', '1e-4', '1e-3', '1e-2', '1e-1'])
            ax.set_yticks(range(3), ['1e-4', '1e-3', '1e-2'])
            ax.set(xlabel='Slope rate', ylabel='Readout rate', title=f'{split.capitalize()} E / R · seed {seed}')
            ax.grid(False)
    fig.colorbar(im, ax=axs, label='log10 executed / detached-refit MSE', shrink=.8)
    fig.suptitle('Discovery target r=2, κ=1 · learned directions · 100k\n'
                 'Each refit uses training data; test error is not an approximation floor')
    save(fig, 'readout_tightness.png')

    run.io.write_json(directory/'figure_manifest.json', dict(
        source_sha256=run.sha(__file__), records_sha256=run.sha(directory/'records.json'),
        curves_sha256=run.sha(directory/'curves.npz'), figures=made))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=study.ROOT)
    build(parser.parse_args().root)
