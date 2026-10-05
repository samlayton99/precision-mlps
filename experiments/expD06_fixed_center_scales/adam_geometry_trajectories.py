"""Compare saved Adam geometry distributions and executed/refitted learning."""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.linalg import svd

from . import core, diagnostics, lr_sweep as sweep
from .adam_late_slope_analysis import ROOT, read_state
from .lr_sweep_analysis import reference_refit
from .lr_sweep_run import write_json

OUTPUT = ROOT.parent / "adam_center_analysis/geometry_trajectories"
STEPS = (1000, 5000, 10000, 20000)
ARMS = ((2, "h_inv_h"), (4, "h_inv_h2"))


def collect():
    g = core.geometry(sweep.WIDTHS[512])
    x, xe = np.linspace(-1, 1, 16*g.n+1), diagnostics.midpoint_grid(32768)
    # These four vectors are orthonormal on this midpoint grid.
    modes = np.sqrt(2) * np.array([np.sin(2*np.pi*k*xe) for k in (1, 10)]
                                  + [np.cos(2*np.pi*k*xe) for k in (1, 10)])
    np.testing.assert_allclose(modes @ modes.T / len(xe), np.eye(4), atol=1e-14)
    records, arrays = [], {}
    for target, seed in itertools.product(("runge", "mixed"), (0, 1)):
        folder = ROOT / f"W512_{target}_adam_s{seed}_centers_sqrt_h"
        evidence = json.loads((folder / "analysis.json").read_text())
        saved = {r["prescription"]: r for r in evidence["results"]}
        saved_refits = {r["run_id"]: r["final_refits"] for r in evidence["refits"]}
        with np.load(folder / "trace.npz") as trace:
            losses = trace["values"][:, :, 0]
        y, ye = [sweep.target(grid, target, np) for grid in (x, xe)]
        for step in STEPS:
            state = read_state(folder, step)
            for idx, arm in ARMS:
                c, gamma, centers = [state["params"][name][idx] for name in ("c", "gamma", "centers")]
                phi, phie = [diagnostics.features(grid, centers, gamma) for grid in (x, xe)]
                residual = phie @ c - ye
                np.testing.assert_allclose(np.mean((phi @ c-y)**2), state["mse"][idx], rtol=1e-9)
                decomposition = svd(phi*g.d/np.sqrt(len(x)), full_matrices=False, lapack_driver="gesdd")
                refits = [reference_refit(g, gamma, x, y, xe, ye, cutoff, decomposition, centers)
                          for cutoff in (1e-10, 1e-12, 1e-14)]
                activity = np.abs(c[1:]) * phie[:, 1:].std(axis=0)
                lam = np.abs(g.h * gamma)
                order = np.argsort(lam)
                cumulative = np.cumsum(activity[order]) / activity.sum()
                assert np.all(np.isfinite(activity)) and activity.sum() > 0
                row = dict(target=target, seed=seed, width=512, prescription=arm,
                    center_factor="sqrt_h", step=step,
                    executed_midpoint_mse=float(np.mean(residual**2)), refits=refits,
                    window_train_mse=float(losses[max(0, step-2000):step, idx].mean()),
                    lambda_quantiles=np.quantile(lam, (.1, .5, .9)).tolist(),
                    activity_weighted_lambda_median=float(lam[order[np.searchsorted(cumulative, .5)]]),
                    centers_quantiles=np.quantile(centers, (0, .1, .5, .9, 1)).tolist(),
                    adjacent_center_gap_over_h_quantiles=np.quantile(
                        np.diff(np.sort(centers))/g.h, (0, .1, .5, .9, 1)).tolist())
                key = f"{target}_{arm}_s{seed}_t{step}"
                arrays[key + "_lambda"] = lam
                arrays[key + "_centers"] = centers
                arrays[key + "_activity"] = activity
                if target == "mixed":
                    projection = modes @ phie / len(xe)
                    contributions = projection[:, 1:] * c[1:]
                    target_modes = modes @ ye / len(xe)
                    executed_modes = projection @ c
                    np.testing.assert_allclose(contributions.sum(axis=1)+projection[:, 0]*c[0],
                                               modes @ (phie @ c) / len(xe), atol=1e-14)
                    u, singular, vh = decomposition
                    keep = singular > 1e-12 * singular[0]
                    refit_c = g.d * (vh[keep].T @ ((u[:, keep].T @ (y/np.sqrt(len(x)))) / singular[keep]))
                    row.update(target_modes=target_modes.tolist(), executed_modes=executed_modes.tolist(),
                        refit_modes=(projection @ refit_c).tolist())
                    arrays[key + "_mode_contributions"] = contributions
                if step == 20000:
                    np.testing.assert_allclose(row["executed_midpoint_mse"], saved[arm]["final_midpoint_mse"], rtol=1e-7)
                    np.testing.assert_allclose(row["window_train_mse"], saved[arm]["tail_mse"], rtol=1e-13)
                    for actual, expected in zip(refits, saved_refits[saved[arm]["run_id"]]):
                        np.testing.assert_allclose(actual["midpoint_mse"], expected["midpoint_mse"], rtol=1e-10)
                records.append(row)
        print("Read geometry and refitted checkpoints", target, seed, flush=True)
    return records, arrays


def summarize(records):
    summary = []
    for target, (_, arm) in itertools.product(("runge", "mixed"), ARMS):
        means = {}
        for step in STEPS:
            pair = [r for r in records if (r["target"], r["prescription"], r["step"]) == (target, arm, step)]
            assert len(pair) == 2
            means[step] = dict(
                executed=float(np.mean([r["executed_midpoint_mse"] for r in pair])),
                refit=float(np.mean([r["refits"][1]["midpoint_mse"] for r in pair])),
                window=float(np.mean([r["window_train_mse"] for r in pair])))
        speeds = {name: float(np.log10(means[10000][name]/means[20000][name])/10)
                  for name in ("executed", "refit", "window")}
        summary.append(dict(target=target, prescription=arm, checkpoint_means=means,
                            decades_per_1000_updates_10k_to_20k=speeds))
    return summary


def plot(records, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    cdf, ca = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for row, target in enumerate(("runge", "mixed")):
        for col, (_, arm) in enumerate(ARMS):
            ax = axes[row, col]
            for seed, marker in ((0, "o"), (1, "^")):
                key = f"{target}_{arm}_s{seed}_t20000"
                weight = arrays[key+"_activity"]
                points = ax.scatter(arrays[key+"_centers"], arrays[key+"_lambda"],
                    c=np.maximum(weight/weight.sum(), 1e-8), norm=LogNorm(1e-8, 1),
                    cmap="viridis", marker=marker, s=14, alpha=.7, label=f"Seed {seed}")
            ax.set_yscale("symlog", linthresh=1e-3, linscale=.5)
            ax.set(xlabel="Learned center xⱼ", ylabel="|hγⱼ|", title=f"{target}: {arm}")
            if col == 1:
                ax.yaxis.set_major_locator(FixedLocator((.25, .5, 1, 2, 4, 8)))
                ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.axvline(-1, color="gray", lw=.7, ls=":")
            ax.axvline(1, color="gray", lw=.7, ls=":")
            for step, color in zip(STEPS, ("C0", "C1", "C2", "C3")):
                keys = [f"{target}_{arm}_s{seed}_t{step}" for seed in (0, 1)]
                lam = np.concatenate([arrays[k+"_lambda"] for k in keys])
                weight = np.concatenate([arrays[k+"_activity"] / arrays[k+"_activity"].sum() / 2 for k in keys])
                order = np.argsort(lam)
                ca[row, col].plot(lam[order], np.arange(1, len(lam)+1)/len(lam), color=color, label=f"{step//1000}k")
                ca[row, col].plot(lam[order], np.cumsum(weight[order]), color=color, ls="--")
            ca[row, col].set(xscale="log", ylim=(0, 1.02), xlabel="|hγⱼ|", ylabel="Cumulative fraction", title=f"{target}: {arm}")
            if col == 1:
                ca[row, col].xaxis.set_major_locator(FixedLocator((.1, .25, .5, 1, 2, 4, 8)))
                ca[row, col].xaxis.set_major_formatter(ScalarFormatter())
                ca[row, col].xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].legend(loc="lower right")
    fig.colorbar(points, ax=axes, label="Neuron centered-contribution RMS / sum within its run")
    fig.suptitle("Center–slope distributions at 20k: Adam W=512, readout h, centers √h\nVertical axes logarithmic above 0.001, linear below; panel ranges differ")
    fig.savefig(OUTPUT/"center_slope_distributions.png", dpi=170)
    ca[0, 0].legend(loc="upper left")
    cdf.suptitle("Scale distributions over time, both seeds weighted equally\nSolid: neuron counts; dashed: centered-contribution RMS weights")
    cdf.savefig(OUTPUT/"scale_distributions_over_time.png", dpi=170)
    plt.close(fig)
    plt.close(cdf)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for col, target in enumerate(("runge", "mixed")):
        for (_, arm), color in zip(ARMS, ("C0", "C1")):
            means = {name: [] for name in ("executed", "refit")}
            for name, field, ls in (("executed", "executed_midpoint_mse", "-"), ("refit", None, "--")):
                pairs = [[r for r in records if (r["target"], r["prescription"], r["step"]) == (target, arm, step)] for step in STEPS]
                values = np.array([[r[field] if field else r["refits"][1]["midpoint_mse"] for r in pair] for pair in pairs])
                means[name] = values.mean(axis=1)
                axes[0, col].semilogy(STEPS, values.mean(axis=1), color=color, ls=ls, marker="o", label=f"{arm}: {name}")
                axes[0, col].fill_between(STEPS, values.min(axis=1), values.max(axis=1), color=color, alpha=.1)
            axes[1, col].loglog(means["refit"], means["executed"], color=color, marker="o", label=arm)
            for step, xx, yy in zip(STEPS, means["refit"], means["executed"]):
                offset = (7, -14) if target == "mixed" and arm == "h_inv_h2" and step == 20000 else (4, 4)
                axes[1, col].annotate(f"{step//1000}k", (xx, yy), xytext=offset, textcoords="offset points", fontsize=8)
        rows = [r for r in records if r["target"] == target]
        limit = [min(r["refits"][1]["midpoint_mse"] for r in rows)*.5,
                 max(r["executed_midpoint_mse"] for r in rows)*2]
        axes[1, col].plot(limit, limit, "k:", lw=.8)
        axes[0, col].set(title=target, xlabel="Updates", ylabel="Midpoint MSE")
        axes[1, col].set(xlabel="Readout-refit midpoint MSE", ylabel="Executed midpoint MSE")
        axes[0, col].legend(fontsize=8)
    fig.suptitle("Executed and refit learning trajectories at matched rates\nAdam W=512, readout factor h, center factor √h; means and ranges of two seeds")
    fig.savefig(OUTPUT/"executed_refit_trajectories.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, (_, arm) in zip(axes, ARMS):
        for seed, ls in ((0, "-"), (1, "--")):
            key = f"mixed_{arm}_s{seed}_t20000"
            lam, contribution = arrays[key+"_lambda"], arrays[key+"_mode_contributions"]
            record = next(r for r in records if (r["target"], r["prescription"], r["seed"], r["step"])
                          == ("mixed", arm, seed, 20000))
            order = np.argsort(lam)
            for k, color in enumerate(("C0", "C1")):
                cumulative = np.cumsum(contribution[k, order]) / record["target_modes"][k]
                ax.plot(lam[order], cumulative, color=color, ls=ls,
                        label=f"{'Low' if k == 0 else 'High'} frequency, seed {seed}")
        ax.axhline(1, color="gray", lw=.8, ls=":")
        ax.set(xscale="log", title=arm, xlabel="Include neurons with |hγⱼ| ≤ this value",
               ylabel="Signed cumulative coefficient / target coefficient")
        ax.legend(fontsize=8)
    fig.suptitle("Which slopes contribute to each mixed-target frequency?\nAdam W=512, readout factor h, center factor √h, executed readout at 20k")
    fig.savefig(OUTPUT/"frequency_contributions.png", dpi=170)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, arrays = collect()
    write_json(OUTPUT/"checkpoints.json", records)
    write_json(OUTPUT/"summary.json", summarize(records))
    np.savez_compressed(OUTPUT/"neurons.npz", **arrays)
    plot(records, arrays)
    write_json(OUTPUT/"verification.json", dict(checkpoints=len(records), refits=3*len(records),
        checks=["Finite completed saved states", "Saved checkpoint training MSE reconstructed",
                "Eight endpoint scores and all endpoint cutoffs reproduced",
                "Fourier projection basis orthonormal and neuron contributions sum to model projections"],
        primary_cutoff=1e-12, midpoint_points=32768,
        training_points=16*core.geometry(sweep.WIDTHS[512]).n+1,
        center_factor="sqrt_h", width=512, seeds=[0, 1]))


if __name__ == "__main__":
    main()
