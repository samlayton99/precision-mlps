"""Aggregate the archived-state tests and plot the two coordinate probes."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .probe import OUTPUT


def read(stem):
    with (OUTPUT/f"{stem}.csv").open() as stream:
        return list(csv.DictReader(stream))


def vals(rows, key):
    return np.array([float(r[key]) for r in rows])


def sine_summary(rows):
    s, r, net = (vals(rows, k) for k in ("sine_sign", "rest_sign", "net_sign"))
    b, fs, fr = (vals(rows, k) for k in ("amplitude", "sine_force", "rest_force"))
    opposed = (s > 0) & (r < 0)
    return dict(n=len(rows), underfit=np.sum((b > 0) & (b < 1)), target_out=np.sum(s > 0),
                target_sign_correct=np.sum(s == vals(rows, "predicted_sine_sign")),
                rest_in=np.sum(r < 0), target_out_rest_in=opposed.sum(),
                at_least_half_offset=np.sum(opposed & (-fr >= fs/2)),
                reversed_by_rest=np.sum(opposed & (net < 0)),
                unresolved=np.sum((s == 0) | (r == 0) | (net == 0)),
                missing_regenerated=sum(x["null_generated"] == "True" for x in rows),
                missing_plus_1pct_median_percent=100*np.median(vals(rows, "recovered_at_one_percent")))


def chord_summary(rows, transfer=False):
    db, chord = vals(rows, "db"), vals(rows, "chord_db")
    signs = vals(rows, "sign") if transfer else np.sign(db)
    resolved = signs != 0
    err = np.abs((db[resolved]-chord[resolved])/db[resolved])
    return dict(n=len(rows), resolved=resolved.sum(),
                correct=np.sum((np.sign(chord) == signs) & resolved),
                error_percent_quartiles=(100*np.quantile(err, [.25, .5, .75])).tolist(),
                max_error_percent=100*max(err))


def plot(summary):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.7))
    fig.subplots_adjust(left=.09, right=.98, top=.87, bottom=.31, wspace=.42)
    dirs = (("bias_fixed", "Fixed biases", "#236d98"), ("center_fixed", "Fixed centers", "#b05d29"))
    for i, (direction, label, color) in enumerate(dirs):
        group = summary["joint"][direction]
        counts = [group[t]["target_out"] for t in ("sine", "sine32", "sine64")]
        bars = left.bar(np.arange(3)+(i-.5)*.34, counts, width=.32, color=color, label=label)
        left.bar_label(bars, padding=2, fontsize=9)
        q = np.array([group["transfer"][str(m)]["error_percent_quartiles"] for m in (2, 8, 32, 64)])
        right.fill_between(range(4), q[:, 0], q[:, 2], color=color, alpha=.13, linewidth=0)
        right.plot(range(4), q[:, 1], marker=("o", "s")[i], color=color, linewidth=1.8)
    left.set(title="Does steepening help the target sine?", ylabel="Checkpoints out of 27",
             xlabel="Target cycles across the interval", ylim=(0, 30), yticks=[0, 9, 18, 27])
    left.set_xticks(range(3), ["2", "32", "64"])
    right.set(title="Sine response on 29 other targets", xlabel="Probe cycles across the interval",
              ylabel="Two-endpoint prediction error (%)", yscale="log")
    right.set_xticks(range(4), ["2", "8", "32", "64"])
    right.set_yticks([.01, .1, 1, 10, 100], [".01", ".1", "1", "10", "100"])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e8e8", linewidth=.7)
        ax.title.set_fontsize(11)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncols=2,
               frameon=False, bbox_to_anchor=(.5, .005))
    fig.savefig(OUTPUT/"sine_signal_tests.png", dpi=240, facecolor="white")
    plt.close(fig)


def main():
    fixed, joint = read("fixed_center_states"), read("joint_states")
    controls, exact_sines, transfer = read("controls"), read("sine_endpoint_and_harmonic_checks"), read("chord_transfer")
    summary = dict(fixed={k: sine_summary([r for r in fixed if k == "all" or r["method"] == k])
                          for k in ("all", "unscaled", "scaled")}, joint={}, controls={})
    for boundary in ("finite", "periodic"):
        for spread in ("equal", "unequal"):
            rows = [r for r in controls if r["slopes"] == spread and r["boundary"] == boundary]
            summary["controls"][f"{boundary}_{spread}"] = dict(**sine_summary(rows),
                max_transfer_relative_error=max(vals(rows, "transfer_relative_error")))
    for d in ("bias_fixed", "center_fixed"):
        rows = [r for r in joint if r["direction"] == d]
        actual, pred = vals(rows, "net_sign"), np.sign(vals(rows, "predicted_net"))
        pos, neg = actual > 0, actual < 0
        group = dict(n=len(rows), net_out=pos.sum(), net_in=neg.sum(), net_unresolved=np.sum(actual == 0),
                     correct_out=np.sum(pos & (pred > 0)), correct_in=np.sum(neg & (pred < 0)),
                     correct=np.sum((actual != 0) & (actual == pred)),
                     balanced_accuracy=((pred[pos] > 0).mean()+(pred[neg] < 0).mean())/2,
                     median_ac_force_weighted_agreement=np.median(vals(rows, "ac_force_weighted_agreement")),
                     transfer={})
        sines = [r for r in rows if r["amplitude"]]
        group["all_sines"] = sine_summary(sines)
        for target in ("sine", "sine32", "sine64"):
            group[target] = sine_summary([r for r in sines if r["target"] == target])
        measured = [r for r in exact_sines if r["direction"] == d]
        group["unwanted_bin_outward_states"] = np.sum(vals(measured, "absent_outward_bins") > 0)
        group["high_sine_chord"] = chord_summary([r for r in measured if r["target"] != "sine"])
        for m in ("2", "8", "32", "64"):
            group["transfer"][m] = chord_summary([r for r in transfer if r["direction"] == d and r["mode"] == m], True)
        summary["joint"][d] = group
    summary["checks"] = dict(max_archive_force_error=max(abs(float(r["archived_force"])-float(r["measured_net"]))
                                                         for r in fixed+joint),
                             max_null_mode_at_start=max(float(r["null_amplitude"]) for r in fixed+joint
                                                        if r["null_amplitude"]))
    (OUTPUT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, default=lambda x: x.item())+"\n")
    plot(summary)


if __name__ == "__main__":
    main()
