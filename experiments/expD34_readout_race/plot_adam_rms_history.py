"""Plot saved, paired GD/Adam histories; no training or temporal smoothing.

Input: downloaded gamma-20261113/{gd,adam}/W196_s0 manifests and the
200k checkpoints in batches 0000, 0016, 0032, 0048, plus gd/inputs.npz.
This is the earlier campaign's default-initialization cohort, not the G.4
400k GD campaign. Traces resolve 1,000-update intervals only.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


COLORS = {'gd': '#1676B5', 'adam': '#D88A08'}


def predict(p, x):
    gamma, bias, readout = p[:-1].reshape(3, -1)
    return np.tanh(x[:, None]*gamma+bias) @ readout+p[-1]


def main(root):
    manifests = {opt: json.loads((root/opt/'manifest.json').read_text())
                 for opt in COLORS}
    assert manifests['gd']['input_sha256'] == manifests['adam']['input_sha256']
    with np.load(root/'gd'/'inputs.npz', allow_pickle=False) as f:
        initial, x, yy = f['initial'][0], f['x'], f['y']
    s_initial = float(np.linalg.norm(initial[:196])/np.sqrt(196))
    target_rms = np.sqrt(np.mean(yy**2, axis=1))
    np.testing.assert_allclose(target_rms, 1., rtol=3e-15, atol=0)
    initial_loss = .5*np.mean((predict(initial, x)[None, :]-yy)**2, axis=1)
    traces = {}
    rows, step_checks, loss_checks = [], [], []
    for opt, manifest in manifests.items():
        cases, arrays, losses = [], [], []
        for offset in (0, 16, 32, 48):
            file = root/opt/f'batch_{offset:04d}'/'step_0200000.npz'
            batch_cases = manifest['cases'][offset:offset+16]
            with np.load(file, allow_pickle=False) as f:
                np.testing.assert_array_equal(f['hist_step'], np.arange(1000, 200001, 1000))
                np.testing.assert_array_equal(f['state_count'], np.full(16, 200000))
                actual = np.linalg.norm(f['state_p'][:, :196], axis=1)/np.sqrt(196)
                np.testing.assert_allclose(actual, f['hist_gamma'][-1], rtol=1e-14, atol=0)
                arrays.append(f['hist_gamma'].copy())
                losses.append(f['hist_loss'].copy())
                step_checks.append(float(np.max(np.abs(actual-f['hist_gamma'][-1]))))
                actual_loss = np.array([.5*np.mean((predict(p, x)-yy[c['target_index']])**2)
                                        for p, c in zip(f['state_p'], batch_cases)])
                np.testing.assert_allclose(actual_loss, f['hist_loss'][-1], rtol=1e-9, atol=0)
                np.testing.assert_array_equal(f['state_loss'], f['hist_loss'][-1])
                loss_checks.append(float(np.max(np.abs(actual_loss/f['state_loss']-1))))
            cases.extend(batch_cases)
        slopes = np.vstack([np.full(64, s_initial), np.concatenate(arrays, axis=1)])
        loss = np.vstack([[initial_loss[c['target_index']] for c in cases],
                          np.concatenate(losses, axis=1)])
        l2re = np.sqrt(2*loss)/np.array([target_rms[c['target_index']] for c in cases])
        assert np.all(np.isfinite(slopes)) and np.all(np.isfinite(loss))
        assert np.all(loss > 0)
        steps = np.arange(0, 200001, 1000)
        assert {(c['width'], c['seed'], c['initialization']) for c in cases} == {(196, 0, 'default')}
        for eta in (1e-4, 1e-3):
            indices = [i for i, c in enumerate(cases) if c['eta'] == eta]
            names = [cases[i]['target'] for i in indices]
            assert len(names) == len(set(names)) == 32
            traces[opt, eta] = (names, slopes[:, indices])
            for j, name in enumerate(names):
                rows.extend(dict(optimizer=opt, target=name, width=196, seed=0,
                                 initialization='default', learning_rate=eta,
                                 step=int(t), rms_slope=float(s), half_mse=float(l),
                                 mse=float(2*l), training_l2re=float(e))
                            for t, s, l, e in zip(steps, slopes[:, indices[j]],
                                                 loss[:, indices[j]], l2re[:, indices[j]]))
    for eta in (1e-4, 1e-3):
        assert traces['gd', eta][0] == traces['adam', eta][0]
    with (root/'rms_histories.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 200})
    fmt = FuncFormatter(lambda x, pos: f'{x/1000:g}k')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout='constrained')
    for ax, eta in zip(axes, (1e-4, 1e-3)):
        for opt in COLORS:
            names, values = traces[opt, eta]
            ax.plot(steps, values, color=COLORS[opt], alpha=.22, lw=.7)
            ax.plot(steps, np.median(values, axis=1), color=COLORS[opt],
                    lw=2.8, label=f'{opt.upper() if opt == "gd" else "Adam"} median')
        ax.set_title(r'$\eta=10^{%d}$' % round(np.log10(eta)))
        ax.set_xlabel('Completed updates')
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlim(0, 200000)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('RMS slope across neurons')
    axes[0].legend(frameon=False)
    fig.savefig(root/'adam_vs_gd_rms_curves.png')
    quill = {c['gamma_quill'] for c in manifests['adam']['cases'][:64]}
    assert quill == {18.375}
    for ax in axes:
        ax.axhline(18.375, color='#777777', lw=1.4, ls='--', label='QUILL: 18.375')
    axes[0].set_ylim(top=max(axes[0].get_ylim()[1], 18.375*1.05))
    axes[0].legend(frameon=False)
    fig.savefig(root/'adam_vs_gd_rms_curves_with_quill.png')
    plt.close(fig)

    for eta in (1e-4, 1e-3):
        names = traces['adam', eta][0]
        fig, axes = plt.subplots(8, 4, figsize=(12, 17), sharex=True, layout='constrained')
        for j, (ax, name) in enumerate(zip(axes.flat, names)):
            for opt in COLORS:
                ax.plot(steps, traces[opt, eta][1][:, j], color=COLORS[opt],
                        lw=1.3, label='GD' if opt == 'gd' else 'Adam')
            ax.set_title(name, fontsize=10)
            ax.grid(alpha=.18)
            ax.set_xlim(0, 200000)
            ax.set_xticks([0, 100000, 200000])
            ax.xaxis.set_major_formatter(fmt)
            if j % 4 == 0:
                ax.set_ylabel('RMS slope')
            if j >= 28:
                ax.set_xlabel('Updates')
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.savefig(root/f'adam_vs_gd_targets_eta{eta:g}.png')
        plt.close(fig)

    diagnostics = []
    for (opt, eta), (names, values) in traces.items():
        differences = np.diff(values[steps >= 30000], axis=0)
        i, j = np.unravel_index(np.argmax(np.abs(differences)), differences.shape)
        diagnostics.append(dict(optimizer=opt, learning_rate=eta,
            median_rms_200k=float(np.median(values[-1])),
            median_largest_absolute_1k_change=float(np.median(np.max(np.abs(differences), axis=0))),
            largest_absolute_1k_change=float(abs(differences[i, j])),
            signed_change_at_largest=float(differences[i, j]), target_at_largest=names[j],
            interval_at_largest=[int(30000+1000*i), int(31000+1000*i)]))
    summary = dict(trajectories=128, targets=32, width=196, seed=0,
                   initialization='default', horizon=200000, saved_spacing=1000,
                   diagnostics_interval=[30000, 200000],
                   initial_rms=s_initial, max_endpoint_recompute_difference=max(step_checks),
                   max_relative_endpoint_loss_recompute_difference=max(loss_checks),
                   error_definition='Training L2RE = sqrt(2 * half-MSE) / training target RMS',
                   quill_reference=18.375,
                   diagnostics=diagnostics,
                   caveat='Saved-state curves only; no claim about intervening-update smoothness.',
                   overview='Thin lines: each function. Thick lines: cross-function medians.',
                   target_panels='Individual RMS trajectories; independent vertical scales.')
    (root/'curve_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    main(parser.parse_args().directory)
