"""The two approved G.4 layouts, loaded only from measured artifacts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

COLORS = {.01: '#1676B5', .001: '#D88A08', .0001: '#9853AA'}
RATES = (.0001, .001, .01)
SCALES = (1, 2, 4)


def extrema_indices(values, block=500):
    """Retain true minima/maxima, endpoints, and eligibility transitions."""
    chosen = {0, len(values)-1}
    for start in range(0, len(values), block):
        stop = min(start+block, len(values))
        chosen.update((start, stop-1))
        for column in range(values.shape[1]):
            y = values[start:stop, column]
            finite = np.isfinite(y)
            if finite.any():
                indices = np.flatnonzero(finite)
                chosen.add(start+indices[np.argmin(y[finite])])
                chosen.add(start+indices[np.argmax(y[finite])])
    if values.shape[1] >= 4:
        transitions = np.flatnonzero(np.diff(values[:, 3]) != 0)
        chosen.update(transitions.tolist())
        chosen.update((transitions+1).tolist())
    return np.array(sorted(chosen))


def export(fig, stem):
    for extension in ('pdf', 'svg', 'png'):
        path = stem.with_suffix('.'+extension)
        fig.savefig(path, dpi=600 if extension == 'png' else None,
                    bbox_inches='tight', facecolor='white')
        if extension == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def plot(root):
    root = Path(root)
    output = root/'figures'
    output.mkdir(exist_ok=True)
    summaries = json.loads((root/'summary.json').read_text())
    with np.load(root/'group_curves.npz') as z:
        curves = {int(key.split('_')[1]): z[key].copy() for key in z.files}
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 11,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False})
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.9), sharex=True, sharey='row')
    largest_top, largest_bottom = 0., 18.375
    for j, gain in enumerate(SCALES):
        axes[0, j].set_title('Default initialization' if gain == 1 else f'{gain}× initialization')
        for i, eta in enumerate(RATES):
            values = curves[3*i+j][29999:].copy()
            values[~np.isfinite(values)] = np.nan
            x = np.arange(30000, 400001)
            keep = extrema_indices(values)
            axes[0, j].plot(x[keep], values[keep, 0], color=COLORS[eta], lw=1.6)
            axes[1, j].plot(x[keep], values[keep, 1], color=COLORS[eta], lw=1.6)
            axes[1, j].plot(x[keep], values[keep, 2], color=COLORS[eta], lw=1.6, ls='--')
            largest_top = max(largest_top, np.nanmax(values[:, 0]))
            largest_bottom = max(largest_bottom, np.nanmax(values[:, 1:3]))
        axes[1, j].axhline(18.375, color='#888888', lw=1.2)
        axes[1, j].set_xlabel('Completed GD updates')
        for ax in axes[:, j]:
            ax.axvline(200000, color='#aaaaaa', alpha=.35, lw=.8, zorder=0)
            ax.grid(axis='y', color='#dddddd', alpha=.5, lw=.5)
            ax.set_xlim(30000, 400000)
            ax.set_xticks([30000, 100000, 200000, 300000, 400000])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value/1000:g}k'))
    axes[0, 0].set_ylabel(r'Largest $k_n$ observed so far')
    axes[1, 0].set_ylabel('RMS slope across neurons')
    axes[0, 0].set_ylim(-.025*max(largest_top, 1), 1.07*max(largest_top, 1))
    axes[1, 0].set_ylim(0, 1.07*largest_bottom)
    handles = [Line2D([0], [0], color=COLORS[eta], lw=2, label=rf'$\eta=10^{{{int(np.log10(eta))}}}$')
               for eta in (.01, .001, .0001)]
    handles += [Line2D([0], [0], color='#333333', lw=1.6, label='Observed RMS slope'),
                Line2D([0], [0], color='#333333', ls='--', lw=1.6, label='Applicable RMS ceiling'),
                Line2D([0], [0], color='#888888', lw=1.2, label='QUILL construction: 18.375')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .055), ncol=3)
    eligible = sum(r['applicable'] for r in summaries if r['horizon'] == 400000)
    fig.text(.5, .018, f'Maxima across 32 functions per group; one paired initialization seed. '
             f'Applicable ceilings at 400k: {eligible}/288 runs.', ha='center', fontsize=8)
    fig.subplots_adjust(left=.08, right=.99, top=.94, bottom=.22, hspace=.18, wspace=.20)
    export(fig, output/'figure1_rms_slope_budget')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    observed = [.5]
    for i, eta in enumerate((.01, .001, .0001)):
        for j, gain in enumerate(SCALES):
            for horizon, filled, shift in ((200000, False, -.025), (400000, True, .025)):
                row = next(r for r in summaries if r['eta'] == eta and r['initialization_scale'] == gain and r['horizon'] == horizon)
                value = row['c_min']
                if value is None:
                    continue
                observed.append(value)
                ax.plot(j+(i-1)*.15+shift, value, marker='o', ms=6,
                        markeredgecolor=COLORS[eta], markerfacecolor=COLORS[eta] if filled else 'white',
                        markeredgewidth=1.3, ls='none', zorder=3)
    ax.axhline(.5, color='#555555', lw=1.2, ls='--')
    ax.set_xticks([0, 1, 2], ['Default (1×)', '2×', '4×'])
    ax.set_xlabel('Initialization scale')
    ax.set_ylabel('Minimum loss-decrease coefficient')
    span = max(max(observed)-min(observed), .1)
    ax.set_ylim(min(observed)-.08*span, max(observed)+.12*span)
    ax.set_xlim(-.4, 2.4)
    if span > 100:
        ax.set_yscale('symlog', linthresh=1)
    ax.grid(axis='y', color='#dddddd', alpha=.6, lw=.5)
    handles = handles[:3]+[Line2D([0], [0], color='#333333', marker='o', mfc='white', ls='none', label='200k'),
                          Line2D([0], [0], color='#333333', marker='o', ls='none', label='400k'),
                          Line2D([0], [0], color='#555555', ls='--', label=r'Required: $c_n\geq 0.5$')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .04), ncol=3, fontsize=8)
    fig.text(.53, .012, 'Cumulative minima over all 32 functions and every update after 30k.', ha='center', fontsize=8)
    fig.subplots_adjust(left=.13, right=.98, top=.96, bottom=.29)
    export(fig, output/'figure2_loss_decrease')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    plot(args.root)
