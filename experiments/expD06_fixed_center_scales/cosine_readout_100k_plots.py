"""Four-arm accuracy, phase-space, geometry and target-resolved figures."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
import numpy as np

from . import cosine_readout_100k as study, diagnostics
from .cosine_readout_100k_analysis import ARMS
from .function_sweep_100k_plots import TITLES, save

COLORS = dict(A="#1764ab", C="#d87816", early="#8551a8", late="#188568")
LABELS = dict(A="A: constant h", C="C: constant √h", early="Early cosine", late="Late cosine")
ROWS = study.manifest()
AGES = (1000, 20000, 50000, 100000)


def case(name, arm, seed):
    return next(r for r in ROWS if (r["target"], r["setting"], r["seed"]) == (name, arm, seed))


def legend():
    return [Line2D([], [], color=COLORS[arm], label=LABELS[arm]) for arm in ARMS]


def trajectory(records, name, arm, seed):
    identity = case(name, arm, seed)["run_id"]
    return sorted([r for r in records if r["run_id"] == identity and not r["failed_at"]], key=lambda r: r["step"])


def load_target(root, name):
    records, arrays, endpoints = [], {}, []
    for arm in ARMS:
        for seed in (0, 1):
            row = case(name, arm, seed)
            source = root if row["new_training"] else root.parent/"function_sweep_100k"
            path = source/"analysis"/row["group"]
            saved = json.loads(path.with_suffix(".json").read_text())
            records.extend(r for r in saved["checkpoints"] if r["run_id"] == row["run_id"])
            endpoints.extend(r for r in saved["endpoints"] if r["run_id"] == row["run_id"])
            with np.load(path.with_suffix(".npz")) as archive:
                arrays.update({key: archive[key] for key in archive.files if key.startswith(row["run_id"]+"_")})
    return records, arrays, endpoints


def schedules(out):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    updates = np.arange(1, 100001)
    h = 2/467
    for arm in ARMS:
        if arm in study.BOUNDS:
            rates = study.cosine_rate(updates, *study.BOUNDS[arm], .001*np.sqrt(h), .001*h, np)
            ax.plot(updates/1000, rates, color=COLORS[arm], lw=2)
        else:
            ax.axhline(.001*(h if arm == "A" else np.sqrt(h)), color=COLORS[arm], ls="--", lw=1)
    ax.axvline(50, color=".6", ls=":", lw=1)
    ax.set(xlabel="Global updates (thousands)", ylabel="Physical readout and bias learning rate",
           title="Same 50k-update cosine taper, applied early or late", xlim=(0, 100))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend(handles=legend(), loc="center left")
    ax.grid(alpha=.15)
    save(fig, out, "readout_schedules")


def overview(endpoints, windows, out):
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    for i, name in enumerate(study.TARGETS):
        for arm, offset in zip(ARMS, (-.27, -.09, .09, .27)):
            pair = [next(r for r in endpoints if (r["target"], r["setting"], r["seed"]) == (name, arm, seed))["window_100k"]
                    for seed in (0, 1)]
            if any(v is None for v in pair):
                continue
            ax.plot(pair, [i+offset]*2, color=COLORS[arm], alpha=.4, lw=1.5)
            for value, marker in zip(pair, ("o", "^")):
                ax.scatter(value, i+offset, c=COLORS[arm], marker=marker, s=24)
    ax.set_xscale("log")
    ax.set(yticks=range(16), yticklabels=[TITLES[n] for n in study.TARGETS],
           xlabel="Trailing 2k mean training MSE at 100k", title="Both paired seeds · each arm fixed before execution")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.legend(handles=legend()+[Line2D([], [], color=".3", marker=m, ls="", label=f"Seed {s}")
                                for s, m in ((0, "o"), (1, "^"))], loc="outside lower center", ncol=3)
    save(fig, out, "final_accuracy")
    fig, axes = plt.subplots(4, 4, figsize=(17, 12), layout="constrained")
    for ax, name in zip(axes.flat, study.TARGETS):
        for arm in ARMS:
            for seed, ls in ((0, "-"), (1, "--")):
                curve = windows[case(name, arm, seed)["run_id"]+"_window"]
                idx = np.unique(np.r_[np.arange(0, len(curve), 100), len(curve)-1]).astype(int)
                ax.semilogy((idx+2000)/1000, curve[idx], color=COLORS[arm], ls=ls, lw=.9)
        ax.axvline(50, color=".6", ls=":", lw=.7)
        ax.set(title=TITLES[name], xlabel="Updates (thousands)", ylabel="Trailing 2k MSE")
        ax.grid(alpha=.12)
    fig.legend(handles=legend()+[Line2D([], [], color=".3", ls=ls, label=f"Seed {s}")
                                for s, ls in ((0, "-"), (1, "--"))], loc="outside upper center", ncol=6)
    save(fig, out, "learning_histories")


def details(name, records, arrays, out):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), layout="constrained")
    for seed in (0, 1):
        phase, history, cdf, scale = axes[seed]
        for arm in ARMS:
            color = COLORS[arm]
            rows = trajectory(records, name, arm, seed)
            later = [r for r in rows if r["step"] >= 1000]
            xs = [r["refits"][1]["midpoint_mse"] for r in later]
            ys = [r["executed_midpoint_mse"] for r in later]
            phase.loglog(xs, ys, color=color, lw=1)
            for i in range(1, len(later)):
                phase.annotate("", xy=(xs[i], ys[i]), xytext=(xs[i-1], ys[i-1]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=.6, mutation_scale=7))
            for age, marker in zip(AGES, ("o", "s", "D", "^")):
                for x, y, row in zip(xs, ys, later):
                    if row["step"] == age:
                        phase.scatter(x, y, color=color, marker=marker, s=30, edgecolors="black", linewidths=.4, zorder=4)
            identity = case(name, arm, seed)["run_id"]
            curve = arrays[identity+"_window"]
            idx = np.unique(np.r_[np.arange(0, len(curve), 100), len(curve)-1]).astype(int)
            history.semilogy((idx+2000)/1000, curve[idx], color=color, lw=1)
            history.semilogy([r["step"]/1000 for r in later], xs, color=color, ls=":", lw=1.2)
            stem = identity+"_t100000"
            if stem+"_gamma" in arrays:
                lam, weight = abs(2/467*arrays[stem+"_gamma"]), arrays[stem+"_activity"]
                order = np.argsort(lam)
                cdf.plot(lam[order], np.arange(1, len(lam)+1)/len(lam), color=color, lw=1.2)
                if weight.sum():
                    cdf.plot(lam[order], np.cumsum(weight[order])/weight.sum(), color=color, ls=":", lw=1.5)
            ages = [r["step"]/1000 for r in rows]
            scale.plot(ages, [r["lambda_quantiles"][2] for r in rows], color=color, lw=1.1)
            scale.plot(ages, [r["activity_weighted_lambda_quantiles"][1] for r in rows], color=color, ls=":", lw=1.5)
        limits = phase.get_xlim(), phase.get_ylim()
        lo, hi = min(limits[0][0], limits[1][0]), max(limits[0][1], limits[1][1])
        phase.plot([lo, hi], [lo, hi], color=".5", ls=":", lw=.7)
        phase.set(xlim=limits[0], ylim=limits[1], xlabel="Detached-refit MSE R", ylabel="Executed MSE E",
                  title=f"Seed {seed} · phase trajectory\n1k ○ · 20k □ · 50k ◇ · 100k △")
        phase.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        phase.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        history.set(title=f"Seed {seed} · error history\nSolid: 2k window; dotted: refit", xlabel="Updates (thousands)", ylabel="MSE")
        cdf.set(title=f"Seed {seed} · final scale CDF\nSolid: counts; dotted: activity", xlabel="|hγⱼ|", ylabel="Cumulative fraction", ylim=(0, 1.02))
        cdf.set_xscale("symlog", linthresh=1e-3, linscale=.4)
        cdf.set_xlim(left=0)
        scale.set(title=f"Seed {seed} · median scales\nSolid: counts; dotted: activity", xlabel="Updates (thousands)", ylabel="|hγⱼ|")
        scale.set_yscale("symlog", linthresh=1e-3, linscale=.4)
        scale.set_ylim(bottom=0)
        for ax in (history, scale):
            ax.axvline(50, color=".55", ls="--", lw=.7)
        for ax in axes[seed]:
            ax.grid(alpha=.12)
    fig.suptitle(f"{TITLES[name]} · Adam η₀=0.001 · slope 1/h · centers √h\n50k: early taper ends, late taper begins; primary refit cutoff 10⁻¹²", fontsize=13)
    fig.legend(handles=legend(), loc="outside lower center", ncol=4)
    save(fig, out, f"details_{name}")


def geometry(name, seed, arrays, out):
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), layout="constrained", sharex=True, sharey=True)
    all_lam, all_centers = [], []
    for row, arm in enumerate(ARMS):
        for col, age in enumerate(AGES):
            ax = axes[row, col]
            stem = f"{case(name, arm, seed)['run_id']}_t{age}"
            if stem+"_gamma" not in arrays:
                continue
            gamma, centers, weight = [arrays[stem+"_"+key] for key in ("gamma", "centers", "activity")]
            lam = abs(2/467*gamma)
            all_lam.extend(lam)
            all_centers.extend(centers)
            weight = weight/weight.sum() if weight.sum() else np.zeros_like(weight)
            for positive, marker in ((True, "o"), (False, "x")):
                mask = (gamma >= 0) == positive
                ax.scatter(centers[mask], lam[mask], c=np.maximum(weight[mask], 1e-8), cmap="viridis",
                           norm=LogNorm(1e-8, .1), s=8, alpha=.7, marker=marker, rasterized=True)
            ax.set(title=f"{LABELS[arm]} · {age//1000}k", xlabel="Center xⱼ", ylabel="|hγⱼ|")
            ax.set_yscale("symlog", linthresh=1e-3, linscale=.4)
            for edge in (-1, 1):
                ax.axvline(edge, color=".55", ls=":", lw=.7)
    if all_lam:
        axes[0, 0].set_ylim(0, max(all_lam)*1.15)
        left, right = min(all_centers), max(all_centers)
        padding = .03*max(right-left, 1.)
        axes[0, 0].set_xlim(left-padding, right+padding)
    fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(1e-8, .1), cmap="viridis"), ax=axes, shrink=.7,
                 label="Normalized |cⱼ| × std(tanh feature)")
    fig.suptitle(f"{TITLES[name]} · seed {seed} · all 512 neurons · common axes\nCircle: nonnegative γ; cross: negative γ; color: activity share", fontsize=13)
    save(fig, out, f"geometry_{name}_s{seed}")


def frequencies(name, seed, records, arrays, out):
    freq = study.controls.FREQUENCIES[name]
    fig, axes = plt.subplots(4, 2, figsize=(13, 13), layout="constrained")
    for row, arm in enumerate(ARMS):
        error, cdf = axes[row]
        rows = trajectory(records, name, arm, seed)
        ages = [r["step"]/1000 for r in rows]
        stem = case(name, arm, seed)["run_id"]+"_t100000"
        lam = abs(2/467*arrays[stem+"_gamma"]) if stem+"_gamma" in arrays else None
        for j, k in enumerate(freq):
            color = f"C{j}"
            for ls, results in (("-", [r["frequency_error"] for r in rows]),
                               (":", [r["refits"][1]["frequency_error"] for r in rows])):
                error.semilogy(ages, [r["relative_amplitude_phase_error"][j] for r in results], color=color, ls=ls, lw=1)
            if lam is not None:
                contributions = arrays[stem+"_mode_contributions"]
                weight = np.hypot(contributions[j], contributions[j+len(freq)])
                order = np.argsort(lam)
                if weight.sum():
                    cdf.plot(lam[order], np.cumsum(weight[order])/weight.sum(), color=color, lw=1.4)
        error.axvline(50, color=".6", ls="--", lw=.7)
        error.set(title=f"{LABELS[arm]} · solid: executed, dotted: refit", xlabel="Updates (thousands)", ylabel="Relative mode-pair error")
        cdf.set(title=f"{LABELS[arm]} · 100k contribution magnitudes", xlabel="|hγⱼ|", ylabel="Cumulative fraction", ylim=(0, 1.02))
        cdf.set_xscale("symlog", linthresh=1e-3, linscale=.4)
        cdf.set_xlim(left=0)
        error.grid(alpha=.15)
        cdf.grid(alpha=.15)
    fig.suptitle(f"{TITLES[name]} · seed {seed} · sine/cosine pair diagnostics\nMagnitude CDFs measure contributions before cancellation, not unique frequency assignments", fontsize=13)
    fig.legend(handles=[Line2D([], [], color=f"C{j}", label=f"k={k}") for j, k in enumerate(freq)], loc="outside lower center", ncol=len(freq))
    save(fig, out, f"frequency_{name}_s{seed}")


def residuals(name, seed, arrays, out):
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), layout="constrained", sharex=True, sharey="row")
    xe = diagnostics.midpoint_grid(32768)
    for row, arm in enumerate(ARMS):
        for col, age in enumerate((20000, 50000, 100000)):
            ax = axes[row, col]
            stem = f"{case(name, arm, seed)['run_id']}_t{age}"
            for field, color in (("executed_residual", "#1764ab"), ("refit_residual", "#d87816")):
                if stem+"_"+field in arrays:
                    ax.semilogy(xe[::8], np.maximum(abs(arrays[stem+"_"+field][::8]), 1e-20), color=color, lw=.7)
            ax.set(title=f"{LABELS[arm]} · {age//1000}k", xlabel="x", ylabel="Absolute residual")
            ax.grid(alpha=.15)
    fig.suptitle(f"{TITLES[name]} · seed {seed} · spatial residuals\nBlue: executed; orange: detached refit at 10⁻¹²; common vertical scale within each row", fontsize=13)
    save(fig, out, f"residual_{name}_s{seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", choices=study.TARGETS)
    args = parser.parse_args()
    out = study.ROOT/"figures"
    out.mkdir(exist_ok=True)
    schedules(out)
    endpoints, windows = [], {}
    for name in args.target or study.TARGETS:
        records, arrays, scores = load_target(study.ROOT, name)
        endpoints.extend(scores)
        windows.update({k: v for k, v in arrays.items() if k.endswith("_window")})
        details(name, records, arrays, out)
        for seed in (0, 1):
            geometry(name, seed, arrays, out)
            if name in study.controls.FREQUENCIES:
                frequencies(name, seed, records, arrays, out)
            else:
                residuals(name, seed, arrays, out)
        print(name, "figures saved", flush=True)
    if not args.target:
        overview(endpoints, windows, out)


if __name__ == "__main__":
    main()
