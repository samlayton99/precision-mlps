"""Collect numerical evidence and figures. Scientific prose is authored separately."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from . import gamma_budget as b

HORIZONS = (50000, 100000, 200000, 500000, 1000000)
LABELS = ('Default', 'Hidden ×2', 'Hidden ×4', 'Xavier', 'Xavier ×5/3', 'Xavier ×4')


def case_key(row):
    return tuple(row[k] for k in ('optimizer', 'width', 'seed', 'initialization', 'target', 'eta', 'samples'))


def collect(root, bundle=None, case_filter=None, horizons=None):
    rows, progress = [], []
    pattern = f'{bundle}/manifest.json' if bundle else 'W*/manifest.json'
    horizons = HORIZONS if horizons is None else horizons
    for path in sorted(Path(root).glob(pattern)):
        manifest = json.loads(path.read_text())
        cases = manifest['cases']
        for checkpoint in sorted(path.parent.glob('batch_*/latest.npz')):
            offset = int(checkpoint.parent.name.split('_')[1])
            with np.load(checkpoint, allow_pickle=False) as archive:
                f = {k: archive[k] for k in archive.files if k.startswith('hist_') or k == 'state_count'}
                steps = f['hist_step']
                progress.append(dict(bundle=path.parent.name, batch=offset,
                    step=int(f['state_count'][0]), cases=len(f['state_count'])))
                for frame in np.flatnonzero(np.isin(steps, horizons)):
                    step = int(steps[frame])
                    for i, case in enumerate(cases[offset:offset+len(f['state_count'])]):
                        if case_filter and any(case[k] != v for k, v in case_filter.items()):
                            continue
                        for j, restart in enumerate(b.RESTARTS):
                            if step <= restart:
                                continue
                            def value(key):
                                return f['hist_'+key][frame, i, j].item()
                            e0 = np.sqrt(2*value('start_loss'))
                            en = np.sqrt(2*f['hist_loss'][frame, i])
                            k, c = value('K'), value('C')
                            a0 = value('start_gamma2')
                            ceiling = np.sqrt((a0+4*k*e0+case['eta']*c*e0*e0)/case['width'])
                            endpoint2 = (a0+4*k*(e0-en)+case['eta']*c*(e0*e0-en*en))/case['width']
                            bad, unknown = value('bad_count'), value('unknown_count')
                            failed = int(f['hist_failed'][frame, i])
                            status = ('nonfinite' if failed >= 0 else 'premise_failed' if bad else
                                      'unresolved' if unknown else 'valid')
                            valid = (status == 'valid' and value('checked') == step-restart and np.isfinite(ceiling))
                            row = dict(**case, step=step, restart=restart, status=status, bound_valid=bool(valid),
                                E0=float(e0), E=float(en), K=k, C=c,
                                gamma0=float(np.sqrt(a0/case['width'])),
                                gamma=float(f['hist_gamma'][frame, i]),
                                max_gamma=float(np.sqrt(value('max_gamma2')/case['width'])),
                                ceiling=float(ceiling), endpoint_bound=float(np.sqrt(np.maximum(0., endpoint2))),
                                ceiling_ratio=float(ceiling/case['gamma_quill']),
                                max_gamma_ratio=float(np.sqrt(value('max_gamma2')/case['width'])/case['gamma_quill']),
                                failed_step=failed)
                            row['loss_budget_ratio'] = row['endpoint_bound']/case['gamma_quill']
                            for key in ('k_step', 'first_bad', 'first_unknown', 'bad_count', 'unknown_count',
                                        'checked', 'min_slack', 'min_descent_ratio', 'max_identity'):
                                row[key] = value(key)
                            rows.append(row)
    return rows, progress


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def population(root, step=200000):
    """Per-network slope population statistics at one fixed training epoch."""
    rows = []
    for path in sorted(Path(root).glob('W*/manifest.json')):
        manifest = json.loads(path.read_text())
        batch_size = manifest['batch_size']
        for offset in range(0, len(manifest['cases']), batch_size):
            checkpoint = path.parent/f'batch_{offset:04d}'/f'step_{step:07d}.npz'
            with np.load(checkpoint, allow_pickle=False) as f:
                parameters, ages = f['state_p'], f['state_count']
            if not np.all(ages == step):
                raise ValueError('Population summary requires the requested optimizer age')
            for i, case in enumerate(manifest['cases'][offset:offset+len(ages)]):
                gamma = np.abs(parameters[i, :case['width']])
                values = dict(mean_abs_gamma=float(np.mean(gamma)),
                              median_abs_gamma=float(np.median(gamma)),
                              rms_gamma=float(np.sqrt(np.mean(gamma*gamma))))
                rows.append(dict(**case, step=step, **values,
                                 **{k+'_ratio': v/case['gamma_quill'] for k, v in values.items()}))
    return rows


def block_results(root):
    """Numeric summaries of the completed Adam block screen and full replay."""
    from collections import defaultdict
    from .gamma_budget_blocks import BLOCKS, ENERGIES
    root = Path(root)
    with (root/'adam_block_screen.csv').open() as f:
        screen = list(csv.DictReader(f))
    with (root/'adam_block_full.csv').open() as f:
        full = list(csv.DictReader(f))
    ledger = json.loads((root/'ledger_block_full.json').read_text())
    if not ledger.get('finished'):
        raise ValueError('Wait for the full block replay to finish before summarizing')
    selection = json.loads((root/'adam_block_full_selection.json').read_text())
    assert len(screen) == 3456*3*len(BLOCKS)*len(ENERGIES)
    assert len(full) == len(selection)

    def key(row):
        return (row['target'], row['initialization'], int(row['width']), int(row['seed']), float(row['eta']))

    def moments(values):
        return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                    p90=float(np.quantile(values, .9)), maximum=float(np.max(values))) if values else None

    windows = defaultdict(list)
    for row in screen:
        windows[(key(row), int(row['block']), row['energy'])].append(row)
    final = {(key(row), int(row['block']), row['energy']): row for row in full}
    assert len(final) == len(full)
    best, table = {}, []
    for block in BLOCKS:
        for energy in ENERGIES:
            group = [(k, rows) for k, rows in windows.items() if k[1:] == (block, energy)]
            assert len(group) == 3456
            summary = dict(block=block, energy=energy, runs=3456, screen_pass=0,
                           full_valid=0, failed=0, unresolved=0, V_below_quill=0, U_below_quill=0,
                           median_bound_below_quill=0)
            valid = []
            for identifier, rows in group:
                assert sorted(int(r['restart']) for r in rows) == [30000, 50000, 100000]
                if all(r['bound_valid'] == 'True' for r in rows):
                    summary['screen_pass'] += 1
                    row = final[identifier]
                    if row['full_interval_valid'] == 'True':
                        assert row['bound_valid'] == 'True' and int(row['step']) == 200000
                        assert int(row['blocks_checked']) == 170000//block
                        summary['full_valid'] += 1
                        v, u = float(row['endpoint_bound_ratio']), float(row['ceiling_ratio'])
                        summary['V_below_quill'] += v < 1
                        summary['U_below_quill'] += u < 1
                        summary['median_bound_below_quill'] += int(np.sqrt(2)*v < 1)
                        assert float(row['max_gamma_rms'])/float(row['gamma_quill']) <= v+1e-11
                        valid.append(row)
                        case = identifier[0]
                        if case not in best or v < float(best[case]['endpoint_bound_ratio']):
                            best[case] = row
                        continue
                    status = row['status']
                else:
                    status = 'premise_failed' if any(r['status'] == 'premise_failed' for r in rows) else 'unresolved'
                assert status in ('premise_failed', 'unresolved'), status
                summary['failed' if status == 'premise_failed' else 'unresolved'] += 1
            for name, field in (('V', 'endpoint_bound_ratio'), ('U', 'ceiling_ratio')):
                values = [float(r[field]) for r in valid]
                summary[name+'_mean'] = float(np.mean(values)) if values else None
                summary[name+'_median'] = float(np.median(values)) if values else None
            assert summary['full_valid']+summary['failed']+summary['unresolved'] == 3456
            table.append(summary)
    write_csv(root/'adam_block_summary.csv', table)
    selected = list(best.values())
    write_csv(root/'adam_block_best_valid.csv', selected)
    by_width = []
    for width in b.WIDTHS:
        group = [r for r in selected if int(r['width']) == width]
        values = [float(r['endpoint_bound_ratio']) for r in group]
        by_width.append(dict(width=width, runs=1152, valid_cases=len(group),
            V_mean=float(np.mean(values)) if values else None,
            V_median=float(np.median(values)) if values else None,
            mean_bound_below_quill=sum(v < 1 for v in values),
            median_bound_below_quill=sum(int(v < 1/np.sqrt(2)) for v in values)))
    write_csv(root/'adam_block_by_width.csv', by_width)
    with (root/'adam_population_200k.csv').open() as f:
        original = {key(row): row for row in csv.DictReader(f)}
    reached = {key(row): row for row in full if int(row['step']) == 200000}
    differences = {name: max((abs(float(row[field])-float(original[case][reference]))/
                    max(1., abs(float(original[case][reference]))) for case, row in reached.items()), default=0.)
                   for name, field, reference in (
                       ('rms', 'gamma_rms', 'rms_gamma'),
                       ('mean', 'gamma_mean', 'mean_abs_gamma'),
                       ('median', 'gamma_median', 'median_abs_gamma'))}
    result = dict(runs=3456, screen_windows=len(screen), full_settings=len(full),
        full_cases=len({key(r) for r in full}), valid_cases=len(best),
        valid_mean_bounds_below_quill=sum(float(r['endpoint_bound_ratio']) < 1 for r in selected),
        valid_median_bounds_below_quill=sum(int(float(r['endpoint_bound_ratio']) < 1/np.sqrt(2)) for r in selected),
        valid_by_initialization=dict(Counter(r['initialization'] for r in selected)),
        valid_by_width=dict(Counter(r['width'] for r in selected)),
        valid_by_eta=dict(Counter(r['eta'] for r in selected)),
        best_V_ratio=moments([float(r['endpoint_bound_ratio']) for r in selected]),
        best_U_ratio=moments([float(r['ceiling_ratio']) for r in selected]),
        population_mean_ratio=moments([float(r['gamma_mean'])/float(r['gamma_quill']) for r in selected]),
        population_median_ratio=moments([float(r['gamma_median'])/float(r['gamma_quill']) for r in selected]),
        original_endpoint_comparison=dict(cases=len(reached), max_scaled_differences=differences),
        max_identity=max(float(r['max_identity']) for r in screen+full),
        full_epoch_distribution=dict(Counter(r['step'] for r in full)),
        tables=table, by_width=by_width)
    (root/'adam_block_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def load_rows(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    string = {'target', 'initialization', 'optimizer', 'status'}
    for row in rows:
        for key in row:
            if key == 'bound_valid':
                row[key] = row[key] == 'True'
            elif key not in string:
                row[key] = float(row[key])
        row['loss_budget_ratio'] = row['endpoint_bound']/row['gamma_quill']
    return rows


def statistics(rows):
    output = []
    groups = sorted({(r['optimizer'], r['step'], r['restart'], r['width'], r['initialization']) for r in rows})
    for optimizer, step, restart, width, family in groups:
        selected = [r for r in rows if (r['optimizer'], r['step'], r['restart'], r['width'], r['initialization'])
                    == (optimizer, step, restart, width, family)]
        valid = [r for r in selected if r['bound_valid']]
        row = dict(optimizer=optimizer, step=step, restart=restart, width=width, initialization=family,
                   runs=len(selected), valid=len(valid), below_quill=sum(r['ceiling_ratio'] < 1 for r in valid),
                   **{s: sum(r['status'] == s for r in selected) for s in ('premise_failed', 'unresolved', 'nonfinite')})
        for field in ('K', 'ceiling_ratio', 'loss_budget_ratio', 'max_gamma_ratio'):
            values = [r[field] for r in valid]
            row[field+'_median'] = float(np.median(values)) if values else None
            row[field+'_max'] = float(max(values)) if values else None
        output.append(row)
    return output


def plot(rows, output, horizon=200000, restart=30000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    output = Path(output)
    primary = [r for r in rows if r['restart'] == restart and r['step'] == horizon]
    if not primary:
        return
    optimizer = primary[0]['optimizer']
    colors = plt.cm.tab10(np.arange(6))
    for field, title, suffix in (
        ('ceiling_ratio', 'Constant ceilings', 'ceilings'),
        ('loss_budget_ratio', 'Bounds using the actual loss decrease', 'loss_budget')):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
        rng = np.random.default_rng(0)
        for ax, width in zip(axes, b.WIDTHS):
            counts = []
            for j, family in enumerate(b.INITS):
                all_rows = [r for r in primary if r['width'] == width and r['initialization'] == family]
                selected = [r for r in all_rows if r['bound_valid']]
                counts.append(f'{len(selected)}/{len(all_rows)}')
                if selected:
                    pos = j+rng.uniform(-.13, .13, len(selected))
                    ax.scatter(pos, [r[field] for r in selected], s=9, color=colors[j], alpha=.35)
                if all_rows:
                    ax.scatter(j, np.median([r['max_gamma_ratio'] for r in all_rows]), marker='_', s=160, color='black', zorder=3)
            ax.axhline(1, color='black', linestyle='--', linewidth=1)
            ax.set(yscale='log', title=f'Width {width}', xticks=range(6),
                   xticklabels=[f'{f}\n{c}' for f, c in zip(LABELS, counts)])
            ax.tick_params(axis='x', rotation=55, labelsize=8)
            ax.grid(axis='y', alpha=.2)
        axes[0].set_ylabel('Slope scale / QUILL reference')
        fig.suptitle(f'{optimizer.upper()}: {title} (dots), observed median maxima (black marks)\n'
                     f'{restart/1000:g}k–{horizon/1000:g}k; labels give valid / available runs')
        fig.tight_layout()
        fig.savefig(output/f'{optimizer}_{suffix}.png', dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    categories = ('valid_below', 'valid_above', 'unresolved', 'premise_failed', 'nonfinite')
    labels = ('Valid, below QUILL', 'Valid, at/above QUILL', 'Numerically unresolved', 'Premise failed', 'Nonfinite')
    bottom = np.zeros(6)
    for cat, label, color in zip(categories, labels, ('#237b45', '#dbb23b', '#8296aa', '#c74e4e', '#333333')):
        heights = []
        for family in b.INITS:
            selected = [r for r in primary if r['initialization'] == family]
            n = sum((r['bound_valid'] and ((r['ceiling_ratio'] < 1) == (cat == 'valid_below')))
                    if cat.startswith('valid_') else r['status'] == cat for r in selected)
            heights.append(n)
        ax.bar(range(6), heights, bottom=bottom, label=label, color=color)
        bottom += heights
    ax.set(xticks=range(6), xticklabels=LABELS, ylabel='Runs', ylim=(0, max(1., max(bottom)*1.1)),
           title=f'{optimizer.upper()}: audit status and constant ceilings ({restart/1000:g}k–{horizon/1000:g}k)')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/f'{optimizer}_status.png', dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    completed_keys = {case_key(r) for r in primary if np.isfinite(r['K'])}
    matched = [r for r in rows if case_key(r) in completed_keys]
    for ax, width in zip(axes, b.WIDTHS):
        for j, family in enumerate(b.INITS):
            medians, maxima, hs = [], [], []
            horizons = [h for h in HORIZONS if restart < h <= horizon]
            for h in horizons:
                selected = [r['K'] for r in matched if r['restart'] == restart and r['step'] == h
                            and r['width'] == width and r['initialization'] == family and np.isfinite(r['K'])]
                if selected:
                    hs.append(h); medians.append(np.median(selected)); maxima.append(max(selected))
            if hs:
                ax.plot(hs, medians, 'o-', color=colors[j], label=LABELS[j])
                ax.plot(hs, maxima, ':', color=colors[j], alpha=.7)
        ax.set(title=f'Width {width}', xlabel=f'{optimizer.upper()} update (log scale)', yscale='symlog', xscale='log',
               xticks=horizons, xticklabels=[f'{h/1000:g}k' if h < 1000000 else '1M' for h in horizons])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2)
    axes[0].set_ylabel(r'Measured $K_T$ (solid median, dotted maximum)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=6, fontsize=8)
    fig.suptitle(f'{len(completed_keys)} matched trajectories with finite K through {horizon/1000:g}k', y=.99)
    fig.subplots_adjust(left=.08, right=.99, bottom=.15, top=.74, wspace=.12)
    fig.savefig(output/f'{optimizer}_K_horizons.png', dpi=180, bbox_inches='tight'); plt.close(fig)

    valid = [r for r in primary if r['bound_valid']]
    if valid:
        upper = max(1000.273, max(r['K'] for r in valid))*2
        thresholds = np.r_[0., np.geomspace(1e-3, max(1., upper), 250), 1000.273]
        thresholds.sort()
        covered, useful = [], []
        for k in thresholds:
            covered.append(sum(r['K'] <= k for r in valid)/len(primary))
            useful.append(sum(r['K'] <= k and np.sqrt(r['gamma0']**2+
                (4*k*r['E0']+r['eta']*r['C']*r['E0']**2)/r['width']) < r['gamma_quill'] for r in valid)/len(primary))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(thresholds, covered, label='Premises supported with this K')
        ax.plot(thresholds, useful, label='Supported and ceiling below QUILL')
        ax.axvline(1000.273, color='gray', linestyle=':', label="Note's K")
        ax.set(xscale='symlog', xlim=(0, thresholds[-1]), xlabel='Shared K (sensitivity analysis)',
               ylabel='Fraction of all available runs', ylim=(0, 1.02))
        ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(output/f'{optimizer}_K_coverage.png', dpi=180); plt.close(fig)


def paired_comparison(rows, reference, output, horizon=200000, restart=30000, grid=False):
    """Compare matched experiments; a GD reference never becomes an Adam bound."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = ('width', 'seed', 'initialization', 'target', 'eta')
    fields += ('optimizer',) if grid else ('samples',)
    def key(row):
        return tuple(row[k] for k in fields)
    selected = [r for r in rows if r['step'] == horizon and r['restart'] == restart]
    base = {key(r): r for r in reference if r['step'] == horizon and r['restart'] == restart}
    pairs = [(r, base[key(r)]) for r in selected if key(r) in base]
    if not pairs:
        return
    evidence = []
    for row, ref in pairs:
        evidence.append(dict(**{k: row[k] for k in fields}, step=horizon, restart=restart,
            comparison_optimizer=row['optimizer'], reference_optimizer=ref['optimizer'],
            comparison_samples=row['samples'], reference_samples=ref['samples'],
            comparison_status=row['status'], reference_status=ref['status'],
            comparison_max_gamma_ratio=row['max_gamma_ratio'], reference_max_gamma_ratio=ref['max_gamma_ratio'],
            comparison_ceiling_ratio=row['ceiling_ratio'], reference_ceiling_ratio=ref['ceiling_ratio'],
            comparison_loss_budget_ratio=row['loss_budget_ratio'], reference_loss_budget_ratio=ref['loss_budget_ratio'],
            comparison_K=row['K'], reference_K=ref['K'],
            comparison_valid=row['bound_valid'], reference_valid=ref['bound_valid']))
    name = 'grid_comparison' if grid else 'optimizer_comparison'
    write_csv(Path(output)/f'{name}.csv', evidence)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = plt.cm.tab10(np.arange(3))
    for width, color in zip(b.WIDTHS, colors):
        group = [(r, ref) for r, ref in pairs if r['width'] == width]
        if not group:
            continue
        axes[0].scatter([ref['max_gamma_ratio'] for r, ref in group],
                        [r['max_gamma_ratio'] for r, ref in group],
                        s=16, alpha=.6, color=color, label=f'Width {width}')
        valid = [(r, ref) for r, ref in group if r['bound_valid'] and ref['bound_valid']]
        if valid:
            axes[1].scatter([ref['ceiling_ratio'] for r, ref in valid],
                            [r['ceiling_ratio'] for r, ref in valid], s=16, alpha=.6, color=color)
    valid_count = sum(r['bound_valid'] and ref['bound_valid'] for r, ref in pairs)
    labels = ('1,024 samples', '2,048 samples') if grid else ('GD', 'Adam')
    for ax, quantity in zip(axes, ('Observed maximum RMS slope / QUILL', 'Valid ceiling / QUILL')):
        ax.set(xscale='log', yscale='log', xlabel=f'{labels[0]}: {quantity}', ylabel=f'{labels[1]}: {quantity}')
        limits = [*ax.get_xlim(), *ax.get_ylim(), 1.]
        lo, hi = max(min(limits), 1e-8), max(limits)
        ax.plot([lo, hi], [lo, hi], ':', color='gray', linewidth=1)
        ax.axhline(1, color='gray', linewidth=.6); ax.axvline(1, color='gray', linewidth=.6)
        ax.set(xlim=(lo, hi), ylim=(lo, hi)); ax.grid(alpha=.15)
    axes[0].set_title(f'All {len(pairs)} matched runs')
    axes[1].set_title(f'Both intervals valid: {valid_count}/{len(pairs)}')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{restart/1000:g}k–{horizon/1000:g}k; '
                 + ('same target normalization' if grid else 'each bound uses its own optimizer premises'))
    fig.tight_layout(); fig.savefig(Path(output)/f'{name}.png', dpi=180); plt.close(fig)


def plot_case(rows, output):
    """The diagnosed Xavier counterexample and its paired initialization controls."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    colors = plt.cm.tab10(np.arange(6))
    for family, label, color in zip(b.INITS, LABELS, colors):
        selected = sorted((r for r in rows if r['restart'] == 30000 and r['initialization'] == family),
                          key=lambda r: r['step'])
        steps = [r['step'] for r in selected]
        axes[0].plot(steps, [r['ceiling_ratio'] if r['bound_valid'] else np.nan for r in selected], color=color, label=label)
        axes[1].plot(steps, [r['gamma']/r['gamma_quill'] for r in selected], color=color)
        axes[1].plot(steps, [r['loss_budget_ratio'] if r['bound_valid'] else np.nan for r in selected],
                     color=color, linestyle=':', linewidth=2)
    for ax in axes:
        ax.axhline(1, color='black', linestyle='--', linewidth=1)
        ax.set(yscale='log', xlabel='GD update', xticks=(50000, 100000, 150000, 200000),
               xticklabels=('50k', '100k', '150k', '200k'))
        ax.grid(alpha=.2)
    axes[0].set(ylabel='RMS slope scale / QUILL', title='Ceiling using all remaining loss')
    axes[1].set_title('Observed gamma and bound using loss decrease')
    axes[1].legend(handles=[Line2D([], [], color='black', label='Observed gamma'),
                           Line2D([], [], color='black', linestyle=':', label='Bound using loss decrease')],
                   loc='upper right', fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .91), ncol=6, fontsize=8)
    fig.suptitle('GD moment5: width 196, seed 1, learning rate 0.001', y=.99)
    fig.subplots_adjust(left=.08, right=.99, bottom=.13, top=.74, wspace=.12)
    fig.savefig(output, dpi=180, bbox_inches='tight'); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--horizon', type=int, default=200000, choices=HORIZONS)
    parser.add_argument('--restart', type=int, default=30000, choices=b.RESTARTS)
    parser.add_argument('--reference-input', type=Path, help='Matched GD data for an Adam comparison')
    parser.add_argument('--coarse-input', type=Path, help='Matched 1,024-sample data for a grid comparison')
    args = parser.parse_args()
    rows = load_rows(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    stats = statistics(rows)
    write_csv(args.output/'group_summary.csv', stats)
    plot(rows, args.output, args.horizon, args.restart)
    for path, grid in ((args.reference_input, False), (args.coarse_input, True)):
        if path:
            paired_comparison(rows, load_rows(path), args.output, args.horizon, args.restart, grid=grid)
    final = [r for r in rows if r['restart'] == args.restart and r['step'] == args.horizon]
    print(json.dumps(dict(horizon=args.horizon, restart=args.restart, runs=len(final), statuses=dict(Counter(r['status'] for r in final)),
                         valid_below_quill=sum(r['bound_valid'] and r['ceiling_ratio'] < 1 for r in final))))


if __name__ == '__main__':
    main()
