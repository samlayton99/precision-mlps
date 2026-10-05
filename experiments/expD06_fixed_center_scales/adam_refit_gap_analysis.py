"""Measure endpoint/readout-refit gaps using the saved Adam campaign only."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

PARENT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales")
ROOT = PARENT / "center_wiggle_20k/center-wiggle-20k-v1"
BASELINE = PARENT / "lr_sweep_20k/xavier-20k-v1"
OUTPUT = PARENT / "center_wiggle_20k/adam_center_analysis/refit_gap"
METRICS = ("median_abs_lambda", "rank_fraction", "center_net_over_h_rms",
           "tail_epsilon_gamma_fraction", "tail_gradient_gamma_rms",
           "tail_delta_lambda_rms", "tail_mse_cv")


def collect():
    cases = [r for r in json.loads((ROOT / "summary.json").read_text())
             if r["optimizer"] == "adam"]
    assert len(cases) == 648 and all(r["status"] == "complete" for r in cases)
    records, hashes = [], {}
    for group in sorted({r["source_group"] for r in cases}):
        selected = [r for r in cases if r["source_group"] == group]
        folder = (BASELINE if selected[0]["reused"] else ROOT) / group
        with np.load(folder / "trace.npz") as saved:
            trace, columns = saved["values"], list(saved["columns"])
        assert trace.shape[:2] == (20000, 9) and np.all(np.isfinite(trace))
        evidence = json.loads((folder / "analysis.json").read_text())
        refits = {r["run_id"]: r["final_refits"] for r in evidence["refits"]}
        for case in selected:
            i = case["row"] - 1
            np.testing.assert_allclose(trace[-2000:, i, columns.index("mse")].mean(),
                                       case["tail_mse"], rtol=1e-13)
            record = {k: case[k] for k in (
                "run_id", "width", "target", "seed", "row", "prescription",
                "slope_power", "center_factor", "source_group", "final_midpoint_mse",
                "refit_midpoint_mse", "median_abs_lambda", "refit_rank",
                "refit_coefficient_l2", "center_net_over_h_rms")}
            ratio = case["final_midpoint_mse"] / case["refit_midpoint_mse"]
            record.update(gap_ratio=ratio, log10_gap=float(np.log10(ratio)),
                          fraction_removed_by_refit=1 - 1 / ratio,
                          rank_fraction=case["refit_rank"] / (case["width"] + 1))
            for field in ("epsilon_c_fraction", "epsilon_gamma_fraction",
                          "gradient_c_rms", "gradient_gamma_rms", "delta_lambda_rms"):
                record[f"tail_{field}"] = float(trace[-2000:, i, columns.index(field)].mean())
            loss = trace[-2000:, i, columns.index("mse")]
            record["tail_mse_cv"] = float(loss.std() / loss.mean())
            for refit in refits[case["run_id"]]:
                record[f"gap_cutoff_{refit['cutoff']:.0e}"] = (
                    case["final_midpoint_mse"] / refit["midpoint_mse"])
            np.testing.assert_allclose(record["gap_cutoff_1e-12"], ratio, rtol=1e-13)
            records.append(record)
        for name in ("analysis.json", "trace.npz"):
            path = folder / name
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return records, hashes


def summarize(records):
    cohorts = {"within_10_percent": [r for r in records if r["gap_ratio"] <= 1.1],
               "within_factor_two": [r for r in records if r["gap_ratio"] <= 2],
               "at_least_100_fold": [r for r in records if r["gap_ratio"] >= 100]}
    counts = {}
    for label, rows in cohorts.items():
        counts[label] = dict(count=len(rows),
            medians={k: float(np.median([r[k] for r in rows])) for k in METRICS},
            targets={t: sum(r["target"] == t for r in rows) for t in ("sine", "mixed", "runge")},
            slope_powers={str(b): sum(r["slope_power"] == b for r in rows) for b in (0, 1, 2)},
            near_all_cutoffs=sum(all(r[f"gap_cutoff_{c}"] <= 1.1
                                    for c in ("1e-10", "1e-12", "1e-14")) for r in rows),
            far_all_cutoffs=sum(all(r[f"gap_cutoff_{c}"] >= 100
                                   for c in ("1e-10", "1e-12", "1e-14")) for r in rows))
    associations = []
    strata = [("all", records)]
    strata += [(f"seed_{s}", [r for r in records if r["seed"] == s]) for s in (0, 1)]
    strata += [(f"{t}_W{w}", [r for r in records if (r["target"], r["width"]) == (t, w)])
               for t, w in itertools.product(("sine", "mixed", "runge"), (256, 512, 1024))]
    for name, rows in strata:
        for metric in METRICS:
            associations.append(dict(stratum=name, metric=metric, count=len(rows),
                spearman=float(spearmanr([r[metric] for r in rows],
                                         [r["log10_gap"] for r in rows]).statistic)))
    return dict(threshold_role="Post-hoc descriptive groups; not optimization acceptance criteria",
                count=len(records), minimum_gap=min(r["gap_ratio"] for r in records),
                cohorts=counts, associations=associations,
                matched_example=[r for r in records if (r["width"], r["target"], r["center_factor"])
                                 == (512, "mixed", "one") and r["row"] in (2, 4)])


def plot(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True)
    for ax, target in zip(axes, ("sine", "runge", "mixed")):
        for power, color, marker, label in ((0, "0.5", "s", "Slope factor 1"),
                (1, "C0", "o", "Slope factor 1/h"), (2, "C1", "^", "Slope factor 1/h²")):
            rows = [r for r in records if r["target"] == target and r["slope_power"] == power]
            ax.scatter([r["median_abs_lambda"] for r in rows], [r["gap_ratio"] for r in rows],
                       c=color, marker=marker, s=18, alpha=.55, label=label)
        ax.axhline(1.1, color="black", lw=.8, ls=":")
        ax.axhline(100, color="black", lw=.8, ls="--")
        ax.set(xscale="log", yscale="log", title=target, xlabel="Median |hγ| (relative steepness)",
               xlim=(1e-11, 10), xticks=(1e-10, 1e-6, 1e-2, 1), ylim=(.6, 5e20))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Actual endpoint MSE / readout-refit MSE")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Adam: readout improvement available at the final geometry\n"
                 "Each point is one run; dotted line = 1.1×, dashed line = 100×")
    fig.tight_layout(rect=(0, .09, 1, .90))
    fig.savefig(output / "gap_vs_steepness.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, hashes = collect()
    summary = summarize(records)
    provenance = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      input_sha256=hashes, endpoint_step=20000, midpoint_points=32768,
                      optimizer_diagnostic_window=[18001, 20000], primary_refit_cutoff=1e-12,
                      checks=["648 complete finite Adam traces", "Final-window scores reproduced",
                              "Primary refit ratios agree across summary and group evidence"])
    for name, value in (("records", records), ("summary", summary), ("provenance", provenance)):
        (OUTPUT / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "records.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    plot(records, OUTPUT)
    print(json.dumps({k: v["count"] for k, v in summary["cohorts"].items()}))


if __name__ == "__main__":
    main()
