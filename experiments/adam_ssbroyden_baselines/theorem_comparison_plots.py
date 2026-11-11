"""Plot the completed sweep and matched BFGS pilot against the scaled SVD."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .campaign_plots import COLORS, LABELS, METHODS, TITLES
from .campaign_study import TARGETS, WIDTHS
from .run import write_json


def draw(sweep_path, pilot_path, construction_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sweep = json.loads(sweep_path.read_text())
    pilot = json.loads(pilot_path.read_text())
    construction = json.loads(construction_path.read_text())
    assert len(sweep) == 225 and len(pilot) == 36 and len(construction) == 15
    reference = {(r["target"], r["width"]): r for r in construction}
    assert len(reference) == 15
    colors = dict(COLORS, bfgs="#7c3e9d")
    labels = dict(LABELS, bfgs="Adam → BFGS")
    groups = (("width-sweep", sweep, METHODS, WIDTHS, {2, 3, 4}),
              ("matched-pilot", pilot, ("ssbroyden", "bfgs", "lbfgs"), (128, 512), {0, 1}))
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    statistics = []
    for evaluation in ("standard", "stable"):
        metric = evaluation+"/report_l2re"
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5), sharex=True, sharey=True)
        for ri, (group, rows, methods, widths, seeds) in enumerate(groups):
            for ax, name in zip(axes[ri], TARGETS):
                for method in methods:
                    medians = []; lower = []; upper = []
                    for width in widths:
                        cells = [r for r in rows if (r["method"], r["target"], r["width"]) == (method, name, width)]
                        assert len(cells) == len(seeds) and {r["seed"] for r in cells} == seeds
                        values = np.array([r[metric] for r in cells])
                        median = float(np.median(values))
                        construction_error = reference[name, width]["selected"][metric]
                        medians.append(median); lower.append(values.min()); upper.append(values.max())
                        statistics.append(dict(group=group, method=method, target=name, width=width,
                            evaluation=evaluation, seeds=len(seeds), median_l2re=median,
                            minimum_l2re=float(values.min()), maximum_l2re=float(values.max()),
                            construction_l2re=construction_error,
                            median_error_ratio_to_construction=median/construction_error))
                        ax.scatter([width]*len(values), values, s=16, color=colors[method], alpha=.55, zorder=3)
                    ax.plot(widths, medians, "o-", color=colors[method], ms=4, lw=1.5)
                    ax.fill_between(widths, lower, upper, color=colors[method], alpha=.11)
                ax.plot(WIDTHS, [reference[name, w]["selected"][metric] for w in WIDTHS],
                        "s--", color="#151515", lw=2, ms=5, zorder=4)
                ax.set(xscale="log", yscale="log", ylim=(2e-16, 2), xlim=(56, 1160))
                ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
                ax.set_yticks([1., 1e-3, 1e-6, 1e-9, 1e-12, 1e-15])
                ax.grid(alpha=.2, which="major")
                ax.set_title(TITLES[name], fontsize=12, pad=8)
            axes[ri, 0].set_ylabel("Relative L² error on report grid")
        for ax in axes[1]:ax.set_xlabel("Actual hidden neurons (including halo)")
        fig.suptitle("FP64 optimization versus the theorem-scaled construction", fontsize=17, y=.985)
        fig.text(.5, .925, "Completed width sweep · 3 seeds · original provisional recipes", ha="center", fontsize=11)
        fig.text(.5, .515, "Matched BFGS development pilot · 2 seeds · 10k Adam + up to 30k finisher updates", ha="center", fontsize=11)
        handles = [Line2D([], [], color=colors[m], marker="o", lw=1.5, ms=4, label=labels[m])
                   for m in (*METHODS, "bfgs")]
        handles.append(Line2D([], [], color="#151515", marker="s", ls="--", lw=2,
                              label=r"Construction: $D_{jj}=\sqrt{\alpha_j}$ + full SVD, cutoff $2^{-53}$"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025), ncol=4,
                   frameon=False, fontsize=9)
        fig.text(.5, .014, "Lines: median; shading: seed range. 4096 fit points; 8192 validation points select checkpoints/bandwidth. "
                 f"8192 independent report points; {evaluation} evaluation.", ha="center", fontsize=8)
        fig.subplots_adjust(left=.067, right=.99, top=.87, bottom=.16, wspace=.12, hspace=.43)
        for ext in ("png", "pdf"):
            fig.savefig(output/f"accuracy-vs-width-theorem-svd-{evaluation}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)
    write_json(output/"comparison-statistics.json", statistics)
    with (output/"comparison-statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
        writer.writeheader(); writer.writerows(statistics)
    write_json(output/"plot-provenance.json", dict(
        input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (sweep_path, pilot_path, construction_path)},
        widths=WIDTHS, sweep_models=len(sweep), pilot_models=len(pilot), construction_models=len(construction),
        aggregation="median and full seed range, not a confidence interval",
        distinction="Pilot seeds 0/1 and matched log-objective recipes are separate from the original sweep seeds 2/3/4.",
        construction="Theorem dictionary and diagonal scaling; measured FP64 SVD accuracy, not a certified theorem bound.",
        bandwidth_selection="Small fixed grid selected on validation; report errors did not select bandwidth."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--construction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.sweep, args.pilot, args.construction, args.output)
