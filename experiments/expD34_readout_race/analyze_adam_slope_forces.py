"""Summarize and plot the saved-state force probe; no generated report prose."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with path.open() as f:
        return [{k: (v if k in ('target', 'initialization') else
                     float(v) if v else None) for k, v in row.items()}
                for row in csv.DictReader(f)]


def summarize(rows):
    def values(key):
        result = np.array([r[key] for r in rows], dtype=float)
        assert np.all(np.isfinite(result)), key
        return result
    ratio = values('refit_to_trained_gradient_norm')
    current, adam = values('trained_radial'), values('adam_radial')
    refit = values('refit_radial')
    radial_ratio = np.abs(refit/current)
    return dict(count=len(rows), trained_outward=int(np.sum(current > 0)),
        adam_outward=int(np.sum(adam > 0)), refit_outward_raw=int(np.sum(refit > 0)),
        preconditioned_outward=int(np.sum(values('preconditioned_gradient_radial') > 0)),
        trained_adam_radial_sign_disagreements=int(np.sum(np.sign(current) != np.sign(adam))),
        adam_opposes_gradient=int(np.sum(values('adam_gradient_cosine') < 0)),
        median_adam_gradient_cosine=float(np.median(values('adam_gradient_cosine'))),
        median_refit_radial_magnitude_ratio=float(np.median(radial_ratio)),
        refit_radial_magnitude_below_1pct=int(np.sum(radial_ratio < .01)),
        refit_radial_magnitude_larger=int(np.sum(radial_ratio > 1)),
        actual_next_rms_increases=int(np.sum(values('next_adam_rms_change') > 0)),
        median_refit_gradient_ratio=float(np.median(ratio)),
        p90_refit_gradient_ratio=float(np.quantile(ratio, .9)),
        refit_gradient_below_1pct=int(np.sum(ratio < .01)),
        refit_gradient_larger=int(np.sum(ratio > 1)),
        median_l2re_improvement=float(np.median(np.sqrt(values('training_mse')/values('refit_mse')))),
        refit_worse_error=int(np.sum(values('refit_mse') > values('training_mse'))),
        median_perpendicular_force_fraction=float(np.median(values('perpendicular_gradient_norm')/
                                                           values('trained_slope_gradient_norm'))),
        refit_projection_radial_sign_disagreements=int(np.sum(np.sign(refit) !=
                                                             np.sign(values('refit_projection_radial')))),
        refit_float64_radial_sign_disagreements=int(np.sum(np.sign(refit) !=
                                                          np.sign(values('refit_float64_radial')))))


def main(root):
    rows = load(root/'forces.csv')
    primary = [r for r in rows if r['cutoff'] == 1e-12]
    assert len(rows) == 768 and len(primary) == 256
    assert len({(r['target'], r['eta'], r['step']) for r in primary}) == 256
    summaries = []
    for cutoff in (1e-10, 1e-12, 1e-14):
        for eta in (1e-4, 1e-3):
            group = [r for r in rows if r['cutoff'] == cutoff and r['eta'] == eta]
            summaries.append(dict(cutoff=cutoff, eta=eta, step='all', **summarize(group)))
            for step in (30000, 50000, 100000, 200000):
                subset = [r for r in group if r['step'] == step]
                assert len(subset) == 32 and len({r['target'] for r in subset}) == 32
                summaries.append(dict(cutoff=cutoff, eta=eta, step=step, **summarize(subset)))
    with (root/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    matched = {}
    for r in rows:
        matched.setdefault((r['target'], r['eta'], r['step']), []).append(r)
    robust_small = sum(all(r['refit_to_trained_gradient_norm'] < .01 for r in rr)
                       for rr in matched.values())
    result = dict(primary=summarize(primary), groups=summaries,
        all_cutoff_refit_gradient_below_1pct=robust_small,
        all_cutoff_refit_radial_below_1pct=sum(all(abs(r['refit_radial']/r['trained_radial']) < .01
                                               for r in rr) for rr in matched.values()),
        all_cutoff_all_evaluation_refit_radial_below_1pct=sum(
            all(abs(r[k]/r['trained_radial']) < .01 for r in rr
                for k in ('refit_radial', 'refit_projection_radial', 'refit_float64_radial'))
            for rr in matched.values()),
        all_cutoff_refit_radial_same_sign=sum(len({np.sign(r['refit_radial']) for r in rr}) == 1
                                             for rr in matched.values()),
        max_archived_gradient_error=max(r['archived_gradient_max_abs_error'] for r in primary),
        max_gradient_split_relative_error=max(r['gradient_split_relative_error'] for r in rows),
        max_slope_update_identity_error=max(r['slope_update_identity_error'] for r in primary))
    (root/'summary.json').write_text(json.dumps(result, indent=2)+'\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout='constrained')
    steps = (30000, 50000, 100000, 200000)
    colors = ('#5E3C99', '#3288BD', '#D88A08', '#B2182B')
    for col, eta in enumerate((1e-4, 1e-3)):
        top, bottom = axes[:, col]
        cohort = [r for r in primary if r['eta'] == eta]
        medians = []
        for i, (step, color) in enumerate(zip(steps, colors)):
            sample = sorted((r for r in cohort if r['step'] == step), key=lambda r:r['target'])
            ratio = [abs(r['refit_radial']/r['trained_radial']) for r in sample]
            top.scatter(i+np.linspace(-.15, .15, 32), ratio, s=13, color=color, alpha=.7)
            medians.append(np.median(ratio))
            bottom.scatter([r['trained_outward_cosine'] for r in sample],
                           [r['adam_outward_cosine'] for r in sample],
                           color=color, s=20, alpha=.65, label=f'{step//1000}k')
        top.plot(range(4), medians, color='black', marker='_', ms=15, lw=1.3, label='Median')
        cutoff_medians = np.array([
            [np.median([abs(r['refit_radial']/r['trained_radial']) for r in rows
                        if r['eta'] == eta and r['step'] == step and r['cutoff'] == cutoff])
             for step in steps] for cutoff in (1e-10, 1e-12, 1e-14)])
        top.fill_between(range(4), cutoff_medians.min(axis=0), cutoff_medians.max(axis=0),
                         color='gray', alpha=.15, label='Median range across cutoffs')
        top.axhline(1, color='gray', ls='--', lw=1)
        top.axhline(.01, color='gray', ls=':', lw=1)
        top.set_yscale('log')
        top.set_xticks(range(4), [f'{s//1000}k' for s in steps])
        top.set_xlabel('Saved update')
        top.set_title(r'$\eta=10^{%d}$' % round(np.log10(eta)))
        top.set_ylabel('Radial-force magnitude\nafter / before readout refit')
        bottom.axhline(0, color='gray', lw=.7)
        bottom.axvline(0, color='gray', lw=.7)
        bottom.set_xlim(-1.02, 1.02)
        bottom.set_ylim(-1.02, 1.02)
        bottom.set_xlabel('Outward cosine: current negative gradient')
        bottom.set_ylabel('Outward cosine: next Adam displacement')
        top.grid(alpha=.15)
        bottom.grid(alpha=.15)
    axes[0, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(root/'slope_force_comparison.png', dpi=180)
    fig.savefig(root/'slope_force_comparison.pdf')
    plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k!='groups'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
