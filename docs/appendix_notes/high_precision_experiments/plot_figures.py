"""Redraw four appendix figures from frozen exports; never trains models.

Run from any directory: python plot_figures.py
Requires numpy and matplotlib. Saved statistics are checked against per-seed
records before plotting. Original-target boosting curves select existing models
by validation error within each parameter budget, with a saved selection trace.
All outputs are local PDF/PNG evidence artifacts.
"""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
TARGETS = ("sine", "sine_mixture", "runge")
TITLES = ("Sine", "Sine mixture", "Runge")
WIDTHS = (8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024)
METHODS = ("ssbroyden", "bfgs", "lbfgs", "adam", "muon", "soap")
SEEDS = (20, 21, 22)
COLORS = dict(construction="#171717", ssbroyden="#0072B2", joint="#0072B2",
              bfgs="#7C3E9D", lbfgs="#D55E00", adam="#E69F00",
              muon="#CC79A7", soap="#009E73", **{"boost-2": "#D55E00", "boost-4": "#7C3E9D"})
LABELS = dict(construction="QUILL + scaled SVD", ssbroyden="SSBroyden", joint="Joint SSBroyden",
              bfgs="BFGS", lbfgs="L-BFGS", adam="Adam", muon="Muon", soap="SOAP",
              **{"boost-2": "Boosting: 2 stages", "boost-4": "Boosting: 4 stages"})


def read(name):
    return json.loads((ROOT / "data" / (name + ".json")).read_text())


def verify():
    manifest = json.loads((ROOT / "source-manifest.json").read_text())
    for item in manifest["files"]:
        assert hashlib.sha256((ROOT / item["file"]).read_bytes()).hexdigest() == item["sha256"], item["file"]
    rows = read("optimizer-rows")
    keys = [(r["method"], r["target"], r["width"], r["seed"]) for r in rows]
    assert Counter(keys) == Counter(product(METHODS, TARGETS, WIDTHS, SEEDS))
    stats = read("optimizer-statistics")
    checked = 0
    for s in stats:
        values = [r[s["evaluation"] + "/report_l2re"] for r in rows
                  if all(r[k] == s[k] for k in ("method", "target", "width"))]
        assert len(values) == 3
        check_summary(s, values)
        checked += 1
    boost = read("boosting-rows")
    for s in read("boosting-statistics"):
        values = [r["report_l2re"] for r in boost if r["available"]
                  and all(r[k] == s[k] for k in ("method", "target", "width"))]
        assert len(values) == (1 if s["method"] == "construction" else 3)
        check_summary(s, values)
        checked += 1
    hard = {r["id"]: r for r in read("hard-rows")}
    picks = read("hard-selections")
    for p in picks:
        r = hard[p["id"]]
        assert r["available"] and r["deployed_parameters"] <= p["budget"]
        assert r["validation_l2re"] == p["validation_l2re"]
    for s in read("hard-statistics"):
        values = [hard[p["id"]]["report_l2re"] for p in picks
                  if all(p[k] == s[k] for k in ("method", "target", "budget"))]
        assert len(values) == (1 if s["method"] == "construction" else 3)
        check_summary(s, values)
        checked += 1
    return dict(input_hashes_verified=len(manifest["files"]), optimizer_cases=len(rows),
                saved_statistic_cells_verified=checked, hard_budget_selections=len(picks),
                metric="standard FP64 report relative L2 error", experiments_rerun=0)


def check_summary(saved, values):
    assert np.all(np.isfinite(values)) and np.all(np.asarray(values) > 0)
    np.testing.assert_allclose([saved[k] for k in ("median_l2re", "minimum_l2re", "maximum_l2re")],
                               [np.median(values), min(values), max(values)], rtol=1e-14, atol=0)


def finish(fig, name):
    # Explicit canvas dimensions keep the PDF at its intended manuscript size.
    fig.savefig(OUT / (name + ".pdf"), metadata={"Creator": "Frozen-export appendix plotting"})
    fig.savefig(OUT / (name + ".png"), dpi=240)
    plt.close(fig)


def axes_style(ax, xlabel, *, limits=(1e-16, 3.)):
    ax.set(yscale="log", ylim=limits, xlabel=xlabel)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", alpha=.22, lw=.5)
    ax.tick_params(length=2.5, width=.6, pad=2)


def band(ax, cell, xkey, method, *, marker="o"):
    cell = sorted(cell, key=lambda r: r[xkey])
    x = [r[xkey] for r in cell]
    y = [r["median_l2re"] for r in cell]
    ax.plot(x, y, color=COLORS[method], marker=marker, ms=2.6,
            lw=1.25 if method == "construction" else 1.0,
            ls="--" if method in ("construction", "joint", "ssbroyden") else "-", zorder=3)
    if method != "construction":
        ax.fill_between(x, [r["minimum_l2re"] for r in cell], [r["maximum_l2re"] for r in cell],
                        color=COLORS[method], alpha=.12, linewidth=0, zorder=1)


def handles(methods):
    return [Line2D([], [], color=COLORS[m], label=LABELS[m], lw=1.2,
                   marker="^" if m == "boost-4" else "o", ms=3,
                   ls="--" if m in ("construction", "joint", "ssbroyden") else "-")
            for m in methods]


def optimizers():
    stats = [r for r in read("optimizer-statistics") if r["evaluation"] == "standard"]
    refs = read("construction")
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.6), sharey=True)
    fig.subplots_adjust(left=.115, right=.965, bottom=.29, top=.90, wspace=.18)
    for ax, target, title in zip(axes, TARGETS, TITLES):
        for method in METHODS:
            cell = [r for r in stats if (r["method"], r["target"]) == (method, target)]
            band(ax, cell, "width", method)
        cell = [dict(width=r["width"], median_l2re=r["selected"]["standard/report_l2re"])
                for r in refs if r["target"] == target and r["status"] == "complete"]
        band(ax, cell, "width", "construction", marker="s")
        axes_style(ax, "Hidden neurons")
        ax.set(xlim=(0, 1050), title=title)
        ax.set_xticks((0, 512, 1024))
    axes[0].set_ylabel(r"Relative $L^2$ error")
    legend = handles((*METHODS, "construction"))
    legend[-1].set_marker("s")
    fig.legend(handles=legend, loc="lower center",
               bbox_to_anchor=(.51, .012), ncol=4, frameon=False,
               columnspacing=1.05, handletextpad=.45, handlelength=1.6, fontsize=7)
    finish(fig, "optimizer-width")


def original_budget_summary(rows):
    """Select independently within each seed, using validation error only."""
    stats, picks = [], []
    methods = ("construction", "ssbroyden", "boost-2", "boost-4")
    for target, method, width in product(TARGETS, methods, WIDTHS):
        budget = 3 * width + 1
        seeds = (None,) if method == "construction" else SEEDS
        chosen = []
        for seed in seeds:
            candidates = [(i, r) for i, r in enumerate(rows) if r["available"]
                          and (r["target"], r["method"], r["seed"]) == (target, method, seed)
                          and r["deployed_parameters"] <= budget]
            if not candidates:
                assert method == "construction"  # No admissible reference at the smallest widths.
                break
            i, r = min(candidates, key=lambda item: (item[1]["validation_l2re"],
                       item[1]["deployed_parameters"], item[1]["nominal_parameters"]))
            chosen.append(r)
            picks.append(dict(target=target, method=method, seed=seed, budget=budget,
                              source_row=i, deployed_parameters=r["deployed_parameters"],
                              validation_l2re=r["validation_l2re"]))
        if chosen:
            assert len(chosen) == len(seeds)
            values = [r["report_l2re"] for r in chosen]
            stats.append(dict(target=target, method=method, budget=budget, seeds=len(seeds),
                              median_l2re=float(np.median(values)),
                              minimum_l2re=min(values), maximum_l2re=max(values)))
    return stats, picks


def original_boosting():
    rows = read("boosting-rows")
    stats, picks = original_budget_summary(rows)
    (OUT / "boosting-original-budget-statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    (OUT / "boosting-original-budget-selections.json").write_text(json.dumps(picks, indent=2) + "\n")
    methods = ("construction", "ssbroyden", "boost-2", "boost-4")
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.55), sharey=True)
    for ax, target, title in zip(axes, TARGETS, TITLES):
        for method in methods:
            band(ax, [r for r in stats if (r["method"], r["target"]) == (method, target)],
                 "budget", method, marker="^" if method == "boost-4" else "o")
            samples = [r for r in rows if r["available"] and
                       (r["method"], r["target"]) == (method, target)]
            ax.scatter([r["deployed_parameters"] for r in samples], [r["report_l2re"] for r in samples],
                       color=COLORS[method], s=4.5, alpha=.30, linewidths=0, zorder=2)
        axes_style(ax, "Parameter budget")
        ax.set(xlim=(0, 3150), title=title)
        ax.set_xticks((0, 1500, 3000))
    axes[0].set_ylabel(r"Relative $L^2$ error")
    legend = handles(methods)
    legend[1].set_label("Joint SSBroyden")
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .005),
               ncol=2, frameon=False, columnspacing=1.5, fontsize=7)
    fig.subplots_adjust(left=.115, right=.985, top=.90, bottom=.30, wspace=.18)
    finish(fig, "boosting-original")


def harder_boosting():
    stats, rows = read("hard-statistics"), read("hard-rows")
    methods = ("construction", "joint", "boost-2", "boost-4")
    names = ("chirp4", "chirp8", "chirp16", "chirp8_ripple20", "ripple10", "ripple20", "ripple40")
    titles = ("Chirp: a = 4", "Chirp: a = 8", "Chirp: a = 16", "Chirp + ripple\na = 8, k = 20",
              "Ripple: k = 10", "Ripple: k = 20", "Ripple: k = 40")
    values = [r["report_l2re"] for r in rows if r["available"]]
    limits = (min(1e-16, min(values) / 2), max(3., max(values) * 2))
    for combined in (False, True):
        if combined:
            fig, ax = plt.subplots(figsize=(3.5, 2.75))
            panels = [(ax, "chirp8_ripple20", "Chirp a = 8 + ripple k = 20")]
            fig.subplots_adjust(left=.18, right=.98, top=.89, bottom=.30)
        else:
            fig, axes = plt.subplots(2, 4, figsize=(5.5, 3.5), sharey=True)
            panels = list(zip(axes.flat, names, titles))
            fig.subplots_adjust(left=.105, right=.985, top=.87, bottom=.13, wspace=.22, hspace=.48)
            axes[1, 3].set_axis_off()
            axes[1, 3].legend(handles=handles(methods), loc="center", frameon=False,
                              fontsize=6.5, handlelength=1.2, handletextpad=.4, labelspacing=1.1)
        for i, (ax, target, title) in enumerate(panels):
            for method in methods:
                band(ax, [r for r in stats if (r["method"], r["target"]) == (method, target)],
                     "budget", method, marker="^" if method == "boost-4" else "o")
                raw = [r for r in rows if r["available"] and
                       (r["method"], r["target"]) == (method, target)]
                ax.scatter([r["deployed_parameters"] for r in raw], [r["report_l2re"] for r in raw],
                           s=4.5, color=COLORS[method], alpha=.30, linewidths=0, zorder=2)
            axes_style(ax, "Parameter budget" if combined or i >= 4 or i == 3 else "", limits=limits)
            ax.set(xlim=(0, 3150), title=title)
            ax.set_xticks((0, 1500, 3000))
            if combined or i in (0, 4):
                ax.set_ylabel(r"Relative $L^2$ error")
        if combined:
            fig.legend(handles=handles(methods), loc="lower center", bbox_to_anchor=(.52, .008),
                       ncol=2, frameon=False, columnspacing=1.5, fontsize=7)
        finish(fig, "boosting-combined" if combined else "boosting-hard-functions")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    audit = verify()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        optimizers()
        original_boosting()
        harder_boosting()
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
