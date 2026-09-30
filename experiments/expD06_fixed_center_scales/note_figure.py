"""Plot every recorded D06 history sample for the fixed-center note; no training.

Run from the repository root:
    MPLCONFIGDIR=/tmp/d06-note-mpl .venv/bin/python -m \
        experiments.expD06_fixed_center_scales.note_figure

The local exports contain 276 saved states, not per-update loss traces. Read the
stored errors directly and compute bandwidth quantiles from the stored slopes;
do not reconstruct losses from checkpoints or interpolate missing observations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/checkpoint_D_optimizers/expD06_fixed_center_scales/parameter_scale_analysis"
DEST = ROOT / "docs/drafts/latex/fixed_center_note_assets"
ARMS = (
    ("scaled", 0.1, "#0072B2", r"Collective: $c=Da,\ \gamma=\lambda/h$"),
    ("parameter_scale", 0.01, "#D55E00", r"Parameter-scale: $c=D^2u,\ \gamma=\lambda/h$"),
)


def load_histories():
    """Check the actual saved iteration grid and identical paired initialization."""
    histories, provenance = {}, []
    for coordinates, eta, _, _ in ARMS:
        for seed in (0, 1):
            key = f"gd_N512_s{seed}_{coordinates}_eta{eta}"
            path = SOURCE / "final" / key / "parameter_history.npz"
            case = json.loads((SOURCE / "states" / key / "case.json").read_text())
            assert (case["optimizer"], case["n"], case["seed"], case["coordinates"], case["eta"]) == (
                "gd", 512, seed, coordinates, eta)
            assert case["constant_shared_rate"] and case["target"] == "sine"
            with np.load(path) as archive:
                history = {name: archive[name] for name in archive.files}
            step = history["step"]
            assert step[0] == 0 and step[-1] == 2_300_000 and np.all(np.diff(step) > 0)
            for metric in ("train_mse", "validation_mse"):
                assert history[metric].shape == step.shape
                assert np.all(np.isfinite(history[metric]) & (history[metric] > 0))
            core = np.abs(history["centers"]) <= 1
            assert core.sum() == 513
            assert np.all(np.isfinite(history["gamma"]))
            history["lambda_quantiles"] = np.quantile(
                np.abs(history["gamma"][:, core]) * (2 / case["n"]), [.1, .5, .9], axis=1)
            histories[coordinates, seed] = history
            provenance.append(dict(
                case=case, source=str(path.relative_to(ROOT)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                saved_samples=len(step), first_iteration=int(step[0]), last_iteration=int(step[-1]),
                final_train_mse=float(history["train_mse"][-1]),
                final_validation_mse=float(history["validation_mse"][-1]),
                final_core_lambda_quantiles=history["lambda_quantiles"][:, -1].tolist()))
    common = histories["scaled", 0]["step"]
    for history in histories.values():
        np.testing.assert_array_equal(history["step"], common)
    for seed in (0, 1):
        for name in ("c", "gamma", "train_mse", "validation_mse"):
            np.testing.assert_allclose(histories["scaled", seed][name][0],
                                       histories["parameter_scale", seed][name][0], rtol=1e-13, atol=1e-15)
    return histories, provenance


def main():
    histories, provenance = load_histories()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 9, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .6, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharex=True)
    fig.subplots_adjust(left=.082, right=.965, bottom=.235, top=.755, wspace=.30)
    for coordinates, eta, color, label in ARMS:
        for seed, style, marker in ((0, "-", "o"), (1, "--", "^")):
            h = histories[coordinates, seed]
            step = h["step"]
            # Every value is plotted. Sparse markers are only a visual aid;
            # both connecting curves include all 276 actual stored observations.
            marker_indices = np.unique(np.searchsorted(step, np.r_[0, np.geomspace(1, step[-1], 17)]))
            axes[0].plot(step, h["train_mse"], color=color, ls=style, lw=1.15)
            axes[0].plot(step, h["validation_mse"], color=color, ls=":", lw=.6,
                         marker=marker, markevery=marker_indices, ms=3.2,
                         mfc="white", mew=.65, zorder=4, clip_on=False)
            lo, median, hi = h["lambda_quantiles"]
            axes[1].fill_between(step, lo, hi, color=color, alpha=.085, linewidth=0)
            axes[1].plot(step, median, color=color, ls=style, lw=1.2)
    for ax in axes:
        # A linear segment includes iteration zero; later decades stay readable.
        ax.set_xscale("symlog", linthresh=10, linscale=.65)
        ax.set_yscale("log")
        ax.set_xlim(0, 2_300_000)
        ax.set_xticks([0, 10, 1_000, 100_000, 2_300_000], ["0", "10", "1k", "100k", "2.3M"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Training iteration")
        ax.grid(axis="y", which="major", color=".90", lw=.5)
        ax.tick_params(which="both", length=3, width=.6)
    axes[0].set(title="A   Training and validation error", ylabel="Mean squared error", ylim=(2e-8, 3))
    axes[1].set(title="B   Core bandwidth", ylabel=r"Core $|\lambda|$", ylim=(2e-5, .7))
    axes[1].axhline(.25, color=".5", ls=":", lw=.7, zorder=0)
    axes[1].text(18, .31, r"Construction reference $0.25$", color=".4", fontsize=6.5)
    seed_handles = [Line2D([], [], color=".25", ls=style, marker=marker, mfc="white",
                           ms=3, lw=1, label=f"Seed {seed}")
                    for seed, style, marker in ((0, "-", "o"), (1, "--", "^"))]
    axes[0].legend(handles=seed_handles, loc="lower left", frameon=False, handlelength=2, borderaxespad=.3)
    fig.text(.5, .972, r"Fixed-center GD  $\cdot$  $N=512$  $\cdot$  paired physical initialization",
             ha="center", va="top", fontsize=9)
    for x, (coordinates, eta, color, label) in zip((.10, .53), ARMS):
        fig.text(x, .885, label + rf"; $\eta={eta:g}$", color=color, fontsize=7.6, va="center")
    fig.text(.082, .025, "Lines: training; symbols: validation\nErrors nearly coincide at saved iterations.", fontsize=6.8)
    fig.text(.565, .025, "Median + 10-90% of core neurons (per seed)\n276 saved samples/run; identical iteration grids.", fontsize=6.8)
    DEST.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(DEST / f"fixed_center_history.{suffix}", dpi=300)
    plt.close(fig)
    (DEST / "fixed_center_history_provenance.json").write_text(json.dumps(dict(
        generator="experiments/expD06_fixed_center_scales/note_figure.py",
        sampling="Every stored history sample; not a per-update trace. Lines connect recorded observations.",
        aggregation="Core-neuron absolute bandwidth quantiles (10%, 50%, 90%), separately for each seed.",
        x_axis="Shared symlog axis: linear through iteration 10, logarithmic thereafter, including zero.",
        rate_selection="Each map's own pilot-selected constant rate; not a matched-rate causal comparison.",
        new_training_steps=0, runs=provenance), indent=2) + "\n")
    print(f"Saved PDF and PNG to {DEST}")


if __name__ == "__main__":
    main()
