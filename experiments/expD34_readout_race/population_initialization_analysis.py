"""Replay weight-size comparisons beyond zero output floors and plot evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import population_initialization_bounds as experiment
from . import population_concentration as pc


LABELS = dict(xavier='Xavier', gain_5_3='Xavier × 5/3', gain_2='Xavier × 2',
              gain_4='Xavier × 4', fan_in='Fan-in', concentrated='Same norm, 1/16 active')
COLORS = ('#777777', '#d18613', '#2468a0')


def replay(trace, target, width, eta):
    """F.6 with measured coefficients; stop computation only at B/B0 > 1e6."""
    count = len(trace['mass'])
    b0 = np.sqrt(trace['mass'][0])
    radius = np.full((count, 3), np.nan)
    floor = np.zeros((count, 3))
    radius[0] = b0
    e0 = float(trace['error'][0])
    for n in range(count):
        row = dict(width=width, **dict(zip(('C4', 'C6', 'C10', 'C14'), trace['chi'][n])))
        for i, model in enumerate(experiment.MODELS):
            b = radius[n, i]
            if not np.isfinite(b):
                continue
            bound = pc.bounds(b, row, target, e0)
            floor[n, i] = max(0., target['fine_norm']-bound['capacity'])/target['target_norm']
            if n+1 < count:
                following = b+eta*(bound[model]+trace['tracking'][n])
                if following/b0 <= 1e6:
                    radius[n+1, i] = following
    # The original scan stops at its first zero output floor. Its informative
    # prefix must agree with this independent scalar replay.
    np.testing.assert_allclose(radius[trace['active']], trace['radius'][trace['active']], rtol=2e-12, atol=2e-12)
    return radius, floor


def extended(root):
    """Four prespecified seed-30 continuations to the paper's 100k horizon."""
    primary = root/'primary'
    manifest = json.loads((primary/'manifest.json').read_text())
    output = root/'extended'
    output.mkdir(exist_ok=True)
    x, _, _, _ = experiment.data(manifest['samples'], 'mixed_sine')
    for target_name in experiment.TARGETS:
        _, y, constants, _ = experiment.data(manifest['samples'], target_name)
        for family in ('xavier', 'gain_5_3'):
            key = f'{target_name}_{family}_W705_s30'
            source = primary/(key+'.npz')
            with np.load(source) as saved:
                initial, p = saved['initial'], saved['restart']
            started = time.monotonic()
            trace = jax.device_get(experiment.continuation(jnp.asarray(p), jnp.asarray(x),
                jnp.asarray(y), jnp.asarray(constants), manifest['eta'], steps=100000))
            np.savez_compressed(output/(key+'.npz'), initial=initial, restart=p, **trace)
            print(json.dumps(dict(extended=key, seconds=round(time.monotonic()-started, 2))), flush=True)
    manifest.update(output=str(output), steps=100000, seeds=[30], families=['xavier', 'gain_5_3'],
                    restart_source=str(primary), warmup_reused=True)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def analyze(root):
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    rows, curves = [], {}
    for panel in ('primary', 'extended', 'resolution_check'):
        directory = root/panel
        if not (directory/'manifest.json').exists():
            continue
        manifest = json.loads((directory/'manifest.json').read_text())
        for path in sorted(directory.glob('*.npz')):
            family = next(f for f in experiment.FAMILIES if f'_{f}_W' in path.stem)
            name = next(t for t in experiment.TARGETS if path.stem.startswith(t+'_'))
            seed = int(path.stem.rsplit('_s', 1)[1])
            width = manifest['width']
            _, _, _, target = experiment.data(manifest['samples'], name)
            with np.load(path) as archive:
                trace = {k: archive[k] for k in archive.files}
            radius, floor = replay(trace, target, width, manifest['eta'])
            actual = np.sqrt(trace['mass'])
            if seed == 30:
                curves[panel, name, family] = dict(radius=radius, floor=floor, actual=actual,
                                                 error=trace['error'], b0=actual[0])
            for i, model in enumerate(experiment.MODELS):
                def first(condition):
                    where = np.flatnonzero(condition)
                    return int(where[0]) if len(where) else None
                valid = np.isfinite(radius[:, i])
                rows.append(dict(panel=panel, target=name, family=family, seed=seed, model=model,
                    samples=manifest['samples'], steps=len(actual)-1,
                    first_zero_floor=first(floor[:, i] <= 0),
                    first_bound_double_initial=first(radius[:, i] >= 2*actual[0]),
                    first_bound_tenfold_actual=first(radius[:, i] >= 10*actual),
                    comparison_cutoff=first(~valid),
                    actual_radius_ratio=float(actual[-1]/actual[0]),
                    maximum_actual_radius_ratio=float(np.max(actual/actual[0])),
                    final_bound_radius_ratio=float(radius[-1, i]/actual[-1]) if valid[-1] else None,
                    minimum_radius_slack=float(np.min(radius[valid, i]/actual[valid])),
                    maximum_floor_excess=float(np.max(floor[:, i]-trace['error'])),
                    final_floor=float(floor[-1, i]), restart_floor=float(floor[0, i]),
                    restart_error=float(trace['error'][0]), final_error=float(trace['error'][-1]),
                    restart_mass=float(trace['mass'][0]), restart_sqrt_chi6=float(np.sqrt(trace['chi'][0, 1])),
                    restart_force=float(trace['force'][0]), restart_tracking=float(trace['tracking'][0]),
                    restart_force_slack=float(trace['speed'][0, i]/trace['force'][0]),
                    minimum_force_slack=float(np.min(trace['speed'][:, i]/trace['force'])),
                    minimum_capacity_slack=float(np.min(trace['capacity']/trace['fine_output'])),
                    max_fine_residual_over_E0=float(np.max(trace['fine_error'])/trace['error'][0]),
                    maximum_loss_increase=float(np.max(np.diff(trace['error']**2/2))),
                    minimum_gram_eigenvalue=float(np.min(trace['gram_min']))))
    experiment.write_csv(output/'comparison_summary.csv', rows)
    plots(root, output, curves)
    print(json.dumps([r for r in rows if r['model']=='target'], indent=2))


def plots(root, output, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (root/'static'/'initial_states.csv').open() as stream:
        static = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout='constrained', sharey=True)
    for ri, target in enumerate(experiment.TARGETS):
        for ci, width in enumerate((177, 705, 1409)):
            ax = axes[ri, ci]
            for fi, family in enumerate(experiment.FAMILIES):
                subset = [r for r in static if r['target']==target and int(r['width'])==width and r['family']==family]
                values = np.array([float(r['floor']) for r in subset])
                ax.plot([fi, fi], [min(values), max(values)], color=COLORS[2])
                ax.scatter(fi, np.median(values), color=COLORS[2], marker='x' if max(values)==0 else 'o', s=30)
            ax.axhline(0, color='.7', lw=.7)
            ax.set(title=f'{target.replace("_", " ")} · W={width}', ylim=(-.035, 1),
                   xticks=range(len(experiment.FAMILIES)),
                   xticklabels=['1', '5/3', '2', '4', 'Fan-in', '1/16 active'])
            ax.tick_params(axis='x', labelsize=8)
            if ci == 0:
                ax.set_ylabel('Relative output-error lower bound')
            if ri == 1:
                ax.set_xlabel('Xavier gain / alternative initialization')
    fig.suptitle('Initialization alone can erase the theorem’s output floor\nTen paired seeds; dots are medians, lines show full ranges')
    fig.savefig(output/'initial_output_floors.png', dpi=180)
    plt.close(fig)

    families = ('xavier', 'gain_5_3', 'gain_4', 'fan_in')
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout='constrained', sharey=True, sharex=True)
    for ri, name in enumerate(experiment.TARGETS):
        for ci, family in enumerate(families):
            key = ('primary', name, family)
            if key not in curves:
                continue
            curve = curves[key]
            t = np.arange(len(curve['actual']))
            ax = axes[ri, ci]
            for index, model in enumerate(experiment.MODELS):
                ax.plot(t, curve['radius'][:, index]/curve['b0'], color=COLORS[index], label=model)
            ax.plot(t, curve['actual']/curve['b0'], color='black', lw=1.5, label='actual')
            ax.set(yscale='log', ylim=(.95, 1000), title=LABELS[family])
            if ci == 0:
                ax.set_ylabel(name.replace('_', ' ')+'\nNorm / restart norm')
            if ri == 1:
                ax.set_xlabel('Further GD updates')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('The size comparison can grow while the measured norm stays nearly fixed\nW=705, seed 30, restart after 25,000 updates; all four initializations')
    fig.savefig(output/'population_norm_bounds.png', dpi=180)
    plt.close(fig)

    if any(k[0]=='extended' for k in curves):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        for ax, name in zip(axes, experiment.TARGETS):
            for family, color in (('xavier', '#2468a0'), ('gain_5_3', '#d18613')):
                key = ('extended', name, family)
                if key not in curves:
                    continue
                curve = curves[key]
                t = np.arange(len(curve['actual']))/1000
                ax.plot(t, curve['error'], color=color, label=LABELS[family]+' actual')
                ax.plot(t, curve['floor'][:, 2], '--', color=color, label=LABELS[family]+' bound')
            ax.set(title=name.replace('_', ' '), xlabel='Further GD updates (thousands)',
                   ylabel='Relative training RMS error', ylim=(-.02, 1))
        axes[0].legend(fontsize=8)
        fig.suptitle('A moderate gain change tested over the paper’s 100,000-update horizon\nSeed 30; strongest of all four Appendix F force allowances')
        fig.savefig(output/'extended_error_floors.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--extend', action='store_true')
    args = parser.parse_args()
    if args.extend:
        extended(args.root)
    else:
        analyze(args.root)
