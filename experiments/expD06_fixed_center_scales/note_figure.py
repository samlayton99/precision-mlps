"""Plot paired plain/scaled GD and Adam for the fixed-center note; no training.

Run from the repository root:
    MPLCONFIGDIR=/tmp/d06-note-mpl .venv/bin/python -m \
        experiments.expD06_fixed_center_scales.note_figure

Read saved validation, bandwidth, and physical readout histories, plus complete
20k-step training-window means. These exports do not contain per-update losses;
never reconstruct them from sparse states or confuse a mean with an endpoint.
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
SOURCE = ROOT / "results/checkpoint_D_optimizers/expD06_fixed_center_scales/stall_analysis"
DEST = ROOT / "docs/drafts/latex/fixed_center_note_assets"
OPTIMIZERS = (("gd", "GD", .01), ("adam", "Adam", .001))
ARMS = (
    ("unscaled", "raw", "#666666", r"Plain: update $c,\gamma$ directly"),
    ("scaled", "both", "#0072B2", r"Scaled: $c=Da,\ \gamma=\lambda/h$"),
)


def load_histories():
    """Check complete windows, matching conditions, and paired physical starts."""
    evidence_path = SOURCE / "evidence.json"
    records = json.loads(evidence_path.read_text())
    with np.load(SOURCE / "construction.npz") as reference:
        core = np.abs(reference["centers"]) <= 1
        assert core.sum() == 513 and float(reference["h"]) == 2 / 512
    histories, provenance = {}, []
    for optimizer, _, eta in OPTIMIZERS:
        for coordinates, arm, _, _ in ARMS:
            for seed in (0, 1):
                group = f"{optimizer}_{coordinates}_{eta:g}"
                matches = [r for r in records if (r["group"], r["seed"]) == (group, seed)]
                assert len(matches) == 1
                record = matches[0]
                case = record["case"]
                assert (case["optimizer"], case["n"], case["seed"], case["arm"],
                        case["rate_r"], case["rate_g"]) == (optimizer, 512, seed, arm, eta, eta)
                assert case["initialization"] == "envelope" and case["target"] == "sine"
                assert case["samples_per_cell"] == 16 and case["validation_points"] == 32768
                assert case["halo_init"] == case["halo_metric"] == "full"
                assert case["bias_rate"] is None and case["epsilon_mode"] == "legacy"
                assert record["offset"] == 0 and record["end"] == 320_000
                path = SOURCE / f"{group}_s{seed}_history.npz"
                with np.load(path) as archive:
                    history = {name: archive[name] for name in archive.files}
                step = history["step"]
                assert step[0] == 0 and step[-1] == 320_000 and np.all(np.diff(step) > 0)
                assert history["validation_mse"].shape == step.shape
                assert np.all(np.isfinite(history["validation_mse"]) & (history["validation_mse"] > 0))
                assert history["lambda"].shape == (len(step), len(core))
                assert np.all(np.isfinite(history["lambda"]))
                np.testing.assert_allclose(history["lambda"], (2 / 512) * history["gamma"], rtol=1e-14)
                history["lambda_quantiles"] = np.quantile(np.abs(history["lambda"][:, core]), [.1, .5, .9], axis=1)
                # Column zero is the output bias; the remaining columns follow
                # the reference centers. Use physical c, not native a = D^-1 c.
                assert history["c"].shape == (len(step), len(core) + 1)
                assert np.all(np.isfinite(history["c"]))
                history["mean_abs_core_readout"] = np.mean(np.abs(history["c"][:, 1:][:, core]), axis=1)
                assert np.all(history["mean_abs_core_readout"] > 0)
                assert np.count_nonzero(step == 1_000) == 1
                history["window_end"] = np.array([w["end"] for w in record["windows"]])
                history["window_mse"] = np.array([w["mean_mse"] for w in record["windows"]])
                np.testing.assert_array_equal(history["window_end"], np.arange(20_000, 320_001, 20_000))
                assert np.all(np.isfinite(history["window_mse"]) & (history["window_mse"] > 0))
                histories[optimizer, coordinates, seed] = history
                provenance.append(dict(
                    case=case, source=str(path.relative_to(ROOT)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    saved_samples=len(step), first_iteration=int(step[0]), last_iteration=int(step[-1]),
                    training_windows=len(record["windows"]),
                    final_training_window_mse=float(history["window_mse"][-1]),
                    final_validation_mse=float(history["validation_mse"][-1]),
                    final_core_lambda_quantiles=history["lambda_quantiles"][:, -1].tolist(),
                    initial_mean_abs_core_readout=float(history["mean_abs_core_readout"][0]),
                    mean_abs_core_readout_at_1k=float(history["mean_abs_core_readout"][step == 1_000][0]),
                    final_mean_abs_core_readout=float(history["mean_abs_core_readout"][-1])))
    # Same physical network across both optimizers and both coordinate maps.
    for seed in (0, 1):
        for optimizer, _, _ in OPTIMIZERS:
            for coordinates, _, _, _ in ARMS:
                for name in ("c", "gamma", "validation_mse"):
                    np.testing.assert_allclose(histories[optimizer, coordinates, seed][name][0],
                                              histories["gd", "unscaled", seed][name][0], rtol=1e-13, atol=1e-15)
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
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=.09, right=.96, bottom=.13, top=.85, wspace=.20, hspace=.20)
    for col, (optimizer, title, eta) in enumerate(OPTIMIZERS):
        axes[0, col].set_title(rf"{title}: $\eta={eta:g}$", fontweight="bold")
        for coordinates, _, color, _ in ARMS:
            for seed, style, marker in ((0, "-", "o"), (1, "--", "^")):
                h = histories[optimizer, coordinates, seed]
                step = h["step"]
                axes[0, col].plot(step, h["validation_mse"], color=color, ls=style, lw=.85,
                                  marker=marker, ms=2.6, mfc="white", mew=.65, clip_on=False)
                # The filled markers are averages of complete training windows,
                # plotted at window ends, never mislabeled as instantaneous MSE.
                axes[0, col].plot(h["window_end"], h["window_mse"], color=color, ls="none",
                                  marker=marker, ms=3.0, mew=.5, clip_on=False)
                lo, median, hi = h["lambda_quantiles"]
                axes[1, col].fill_between(step, lo, hi, color=color, alpha=.085, linewidth=0)
                axes[1, col].plot(step, median, color=color, ls=style, lw=1.1)
                axes[2, col].plot(step, h["mean_abs_core_readout"], color=color, ls=style, lw=1.1)
    for ax in axes.flat:
        # A linear segment includes iteration zero; later decades stay readable.
        ax.set_xscale("symlog", linthresh=10, linscale=.65)
        ax.set_yscale("log")
        ax.set_xlim(0, 320_000)
        ax.set_xticks([0, 10, 1_000, 10_000, 320_000], ["0", "10", "1k", "10k", "320k"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", which="major", color=".90", lw=.5)
        ax.axvline(1_000, color=".75", ls=":", lw=.65, zorder=0)
        ax.tick_params(which="both", length=3, width=.6)
    axes[0, 0].set(ylabel="Mean squared error", ylim=(1e-9, 100), yticks=[100, 1, 1e-3, 1e-6, 1e-9])
    # Some Adam 10th percentiles approach zero. A linear segment shows the
    # complete ribbons without clipping them or compressing 20 log decades.
    axes[1, 0].set_yscale("symlog", linthresh=1e-4, linscale=.5)
    axes[1, 0].set(ylabel=r"Core $|\lambda|$", ylim=(0, .5), yticks=[0, 1e-4, 1e-3, 1e-2, 1e-1])
    for ax in axes[1]:
        ax.axhline(.25, color=".5", ls=":", lw=.7, zorder=0)
    axes[1, 0].text(18, .36, r"Reference $0.25$", color=".4", fontsize=6.5)
    axes[1, 1].text(18, .36, r"Linear below $10^{-4}$; log above", color=".4", fontsize=6.5)
    axes[2, 0].set(ylabel=r"Mean core $|c_j|$", ylim=(.006, 1), yticks=[.01, .1, 1])
    for ax in axes[2]:
        ax.set_xlabel("Training iteration")
    seed_handles = [Line2D([], [], color=".25", ls=style, marker=marker, mfc="white",
                           ms=3, lw=1, label=f"Seed {seed}")
                    for seed, style, marker in ((0, "-", "o"), (1, "--", "^"))]
    axes[0, 0].legend(handles=seed_handles, loc="lower left", frameon=False, handlelength=2, borderaxespad=.3)
    for label, ax in zip("ABCDEF", axes.flat):
        ax.text(0, 1.04, label, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    fig.text(.5, .976, r"Fixed centers, $N=512$  $\cdot$  identical physical initialization within each seed",
             ha="center", va="top", fontsize=9)
    for x, (_, _, color, label) in zip((.13, .56), ARMS):
        fig.text(x, .931, label, color=color, fontsize=8, va="center")
    fig.text(.09, .025, "Error: open markers + lines = saved validation\nFilled markers = training mean over preceding 20k steps", fontsize=6.8)
    fig.text(.59, .025, "Readout: mean absolute physical coefficient, core only\nBias and halos excluded; dotted vertical guide = 1k", fontsize=6.8)
    DEST.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(DEST / f"fixed_center_history.{suffix}", dpi=300)
    plt.close(fig)
    (DEST / "fixed_center_history_provenance.json").write_text(json.dumps(dict(
        generator="experiments/expD06_fixed_center_scales/note_figure.py",
        history_sampling="All 22-26 saved states per run, including zero; no interpolated observations.",
        training_sampling="16 consecutive 20k-step means per run, plotted at window ends. No per-update traces available.",
        training_source=str((SOURCE / "evidence.json").relative_to(ROOT)),
        training_source_sha256=hashlib.sha256((SOURCE / "evidence.json").read_bytes()).hexdigest(),
        geometry_source=str((SOURCE / "construction.npz").relative_to(ROOT)),
        geometry_source_sha256=hashlib.sha256((SOURCE / "construction.npz").read_bytes()).hexdigest(),
        aggregation="Core-neuron absolute bandwidth quantiles (10%, 50%, 90%), separately for each seed.",
        readout_aggregation="Mean absolute physical c_j over the same 513 core neurons; excludes bias and 46 halo neurons. Not the signed mean, RMS, or native-coordinate readout.",
        vertical_guide="Iteration 1000 is a visual reference, not an estimated change point or a learning-rate change.",
        x_axis="Shared symlog axis: linear through iteration 10, logarithmic thereafter, including zero.",
        bandwidth_axis="Symlog, linear below 1e-4 to show near-zero quantiles without truncating ribbons.",
        comparison="Matched scalar rate within each optimizer: GD 0.01, Adam 0.001. Not a best-tuned optimizer ranking.",
        adam="Native beta1/beta2 = 0.9/0.999 and epsilon = 1e-8 in both maps; physical epsilon thresholds differ.",
        new_training_steps=0, runs=provenance), indent=2) + "\n")
    print(f"Saved PDF and PNG to {DEST}")


if __name__ == "__main__":
    main()
