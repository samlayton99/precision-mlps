"""Post-hoc slope motion and frequency sharing in the saved 100k trajectories.

Writes numerical evidence and figures only; the research report is authored
separately. No training or new readout fitting occurs here.
"""
from __future__ import annotations

import hashlib
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from .phase_space_100k_analysis import ROOT, key
from .phase_space_100k_plots import COLORS, H, LABELS, TITLES, save, trajectory
from . import phase_space_100k as study

HALF_Q = brentq(lambda q: q / np.sinh(q) - .5, 1., 4.)
BANDWIDTH_FACTOR = HALF_Q / np.pi**2
INTERVALS = ((0, 20000), (20000, 100000), (50000, 100000), (95000, 100000))


def derivative_response(frequency, gamma):
    """Magnitude of the whole-line Fourier transform of |γ| sech²(γx)/2.

    Frequency is in cycles per unit x. This is a reference for transition
    sharpness, not the finite-domain Fourier spectrum of the tanh itself.
    """
    q = np.pi**2 * np.asarray(frequency) / np.maximum(np.abs(gamma), 1e-250)
    result = np.zeros_like(q, dtype=float)
    small = q < 1e-4
    result[small] = 1 - q[small]**2 / 6
    middle = (q >= 1e-4) & (q < 700)
    result[middle] = 2*q[middle]*np.exp(-q[middle]) / -np.expm1(-2*q[middle])
    return result


def weighted_quantiles(values, weights, probabilities=(.1, .5, .9)):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / np.sum(weights)
    indices = np.minimum(np.searchsorted(cumulative, probabilities), len(values)-1)
    return np.asarray(values)[order[indices]].tolist()


def mode_weights(contributions):
    """Normalized magnitudes of each neuron's sine/cosine projection pair."""
    count = contributions.shape[0] // 2
    magnitudes = np.hypot(contributions[:count], contributions[count:])
    return magnitudes / magnitudes.sum(axis=1, keepdims=True)


def overlap_matrix(weights):
    return np.minimum(weights[:, None, :], weights[None, :, :]).sum(axis=-1)


def motion_rows(records, arrays):
    output = []
    for name, arm, seed in itertools.product(study.TARGETS, study.ARMS, (0, 1)):
        rows = {r["step"]: r for r in trajectory(records, name, arm, seed)}
        for start, end in INTERVALS:
            a, b = [key(name, arm, seed, step) for step in (start, end)]
            old, new = [H*arrays[stem+"_gamma"] for stem in (a, b)]
            delta = new-old
            center_delta = (arrays[b+"_centers"]-arrays[a+"_centers"])/H
            core = np.abs(arrays[key(name, arm, seed, 0)+"_centers"]) <= 1
            weight = arrays[a+"_activity"]+arrays[b+"_activity"]
            weight = weight/weight.sum()
            threshold = .1*np.maximum(np.abs(old), 1e-12)
            changed = np.abs(delta) > threshold
            magnitude_delta = np.abs(new)-np.abs(old)
            path = rows[end]["lambda_path"]-rows[start]["lambda_path"]
            center_path = rows[end]["center_path_over_h"]-rows[start]["center_path_over_h"]
            net, center_net = [float(np.sqrt(np.mean(v*v))) for v in (delta, center_delta)]
            assert path+1e-10 >= net and center_path+1e-8 >= center_net
            output.append(dict(target=name, prescription=arm, seed=seed, start=start, end=end,
                slope_net_rms=net, slope_path=path, slope_net_over_path=net/path,
                slope_magnitude_net_rms=float(np.sqrt(np.mean(magnitude_delta**2))),
                slope_activity_weighted_net_rms=float(np.sqrt(np.dot(weight, delta**2))),
                fraction_slope_changed_over_10pct=float(changed.mean()),
                activity_weighted_fraction_changed_over_10pct=float(weight@changed),
                fraction_magnitude_changed_over_10pct=float(np.mean(np.abs(magnitude_delta)>threshold)),
                fraction_broadened_over_10pct=float(np.mean(magnitude_delta < -threshold)),
                fraction_narrowed_over_10pct=float(np.mean(magnitude_delta > threshold)),
                fraction_sign_flipped=float(np.mean(old*new<0)),
                lambda_quantiles_start=np.quantile(np.abs(old), [.1, .5, .9]).tolist(),
                lambda_quantiles_end=np.quantile(np.abs(new), [.1, .5, .9]).tolist(),
                center_net_over_h_rms=center_net, center_path_over_h=center_path,
                center_core_net_over_h_rms=float(np.sqrt(np.mean(center_delta[core]**2))),
                center_activity_weighted_net_over_h_rms=float(np.sqrt(weight@(center_delta**2))),
                center_abs_net_over_h_quantiles=np.quantile(np.abs(center_delta), [.1, .5, .9]).tolist(),
                executed_mse_reduction=rows[start]["executed_midpoint_mse"]/rows[end]["executed_midpoint_mse"],
                refit_mse_reduction=rows[start]["refits"][1]["midpoint_mse"]/rows[end]["refits"][1]["midpoint_mse"]))
    return output


def bandwidth_rows(records, arrays):
    output = []
    for row in records:
        if row["step"] not in (20000, 50000, 100000):
            continue
        stem = key(row["target"], row["prescription"], row["seed"], row["step"])
        gamma = arrays[stem+"_gamma"]
        bandwidth = BANDWIDTH_FACTOR*np.abs(gamma)
        entry = {field: row[field] for field in ("target", "prescription", "seed", "step")}
        entry.update(bandwidth_count_quantiles=np.quantile(bandwidth, [.1, .5, .9]).tolist(),
            bandwidth_activity_quantiles=weighted_quantiles(bandwidth, arrays[stem+"_activity"]))
        if "frequencies" in row:
            frequencies = row["frequencies"]
            count = len(frequencies)
            contributions = arrays[stem+"_mode_contributions"]
            # Retain sine signs; magnitudes alone cannot describe net amplitude.
            normalized_sines = contributions[:count]/np.asarray(row["target_modes"][:count])[:, None]
            np.testing.assert_allclose(contributions.sum(axis=1), row["executed_modes"], atol=1e-12)
            weights = mode_weights(contributions)
            below = bandwidth <= max(frequencies)
            entry.update(frequencies=frequencies, projection_overlap=overlap_matrix(weights).tolist(),
                modes=[dict(frequency=frequency,
                    bandwidth_quantiles=weighted_quantiles(bandwidth, weights[i]),
                    projection_mass_above_largest_target_frequency=float(weights[i, ~below].sum()),
                    projection_mass_within_factor_two_of_frequency=float(weights[i, (bandwidth>=frequency/2)&(bandwidth<=2*frequency)].sum()),
                    weighted_derivative_response=float(weights[i]@derivative_response(frequency, gamma)),
                    net_sine_amplitude_below_largest_frequency=float(normalized_sines[i, below].sum()),
                    net_sine_amplitude_above_largest_frequency=float(normalized_sines[i, ~below].sum()),
                    net_sine_amplitude=float(normalized_sines[i].sum()),
                    unsigned_sine_amplitude=float(np.abs(normalized_sines[i]).sum()))
                    for i, frequency in enumerate(frequencies)])
        output.append(entry)
    return output


def plot_motion(records, output):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout="constrained", sharex=True)
    for col, name in enumerate(study.TARGETS):
        for arm, color, label in zip(study.ARMS, COLORS, LABELS):
            for seed, ls in ((0, "-"), (1, "--")):
                rows = trajectory(records, name, arm, seed)
                for index, field in enumerate(("delta_lambda_rms", "center_delta_over_h_rms")):
                    values = [r["motion_since_previous"][field]/((r["step"]-r["motion_since_previous"]["from_step"])/1000)
                              for r in rows[1:]]
                    midpoints = [(r["step"]+r["motion_since_previous"]["from_step"])/2000 for r in rows[1:]]
                    axes[index, col].semilogy(midpoints, values, color=color, ls=ls, label=f"{label}, seed {seed}")
                axes[2, col].semilogy([r["step"]/1000 for r in rows[1:]],
                    [r["refits"][1]["midpoint_mse"] for r in rows[1:]], color=color, ls=ls)
        axes[0, col].set_title(TITLES[name])
        for ax in axes[:, col]:
            ax.axvline(20, color=".5", lw=.8, ls=":")
        axes[2, col].set_xlabel("Updates (thousands)")
    for ax, label in zip(axes[:, 0], ("Net slope RMS Δ(hγ) / 1k updates",
                                     "Net center RMS Δx/h / 1k updates", "Detached-refit midpoint MSE")):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Parameter motion and dictionary improvement can diverge\nMotion is net displacement between saved checkpoints; vertical ranges differ by target")
    save(fig, output, "motion_intervals.png")


def plot_slope_trajectories(arrays, output):
    for name in study.TARGETS:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
        maximum = 0.
        for row, (arm, color, label) in enumerate(zip(study.ARMS, COLORS, LABELS)):
            for seed in (0, 1):
                ax = axes[row, seed]
                steps = [s for s in study.REFIT_STEPS if s >= 1000]
                values = np.array([np.abs(H*arrays[key(name, arm, seed, s)+"_gamma"]) for s in steps])
                maximum = max(maximum, float(values.max()))
                ax.plot(np.array(steps)/1000, values, color=color, alpha=.11, lw=.55)
                ax.plot(np.array(steps)/1000, np.median(values, axis=1), color="black", lw=1.3, label="Median of 512 neurons")
                ax.axvline(20, color=".5", lw=.8, ls=":")
                for i, frequency in enumerate(study.FREQUENCIES.get(name, ())):
                    ax.axhline(H*frequency/BANDWIDTH_FACTOR, color=f"C{i+2}", lw=.9, ls="--", label=f"B₅₀ = {frequency}")
                ax.set_yscale("symlog", linthresh=1e-3, linscale=.35)
                ax.set_title(f"{label} · seed {seed}")
                if row == 1:
                    ax.set_xlabel("Updates (thousands)")
                if seed == 0:
                    ax.set_ylabel("Individual slope magnitude |hγⱼ|")
        axes[0, 0].set_ylim(0, maximum*1.12)
        axes[0, 0].legend(fontsize=8)
        detail = ("dashed levels are derivative-bandwidth references, not preferred scales"
                  if name in study.FREQUENCIES else "black lines show the population median")
        fig.suptitle(f"{TITLES[name]}: individual slope trajectories\nEach faint line follows one neuron; {detail}")
        save(fig, output, f"slope_trajectories_{name}.png")


def plot_bandwidths(arrays, output):
    for name, frequencies in study.FREQUENCIES.items():
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True, sharey=True)
        maximum = 0.
        for row, (arm, label) in enumerate(zip(study.ARMS, LABELS)):
            for seed in (0, 1):
                ax = axes[row, seed]
                stem = key(name, arm, seed, 100000)
                bandwidth = BANDWIDTH_FACTOR*np.abs(arrays[stem+"_gamma"])
                maximum = max(maximum, float(bandwidth.max()))
                order = np.argsort(bandwidth)
                weights = mode_weights(arrays[stem+"_mode_contributions"])
                for i, frequency in enumerate(frequencies):
                    ax.step(bandwidth[order], np.cumsum(weights[i, order]), where="post", color=f"C{i}", lw=1.5, label=f"Sine/cosine pair k={frequency}")
                    ax.axvline(frequency, color=f"C{i}", lw=.8, ls=":")
                ax.axvspan(min(frequencies), max(frequencies), color=".85", alpha=.4)
                ax.set_xscale("symlog", linthresh=.01, linscale=.3)
                ax.set(title=f"{label} · seed {seed}", ylim=(0, 1.02))
                if row == 1:
                    ax.set_xlabel("Neuron derivative bandwidth B₅₀ (cycles per unit x)")
                if seed == 0:
                    ax.set_ylabel("Fraction of summed projection magnitudes")
        axes[0, 0].set_xlim(0, maximum*1.12)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{TITLES[name]} at 100k: target frequencies share neuron populations\nEach curve is normalized separately; dotted lines mark target frequencies; signed contributions can cancel")
        save(fig, output, f"bandwidth_contributions_{name}.png")


def main():
    from pathlib import Path
    source = ROOT/"analysis"
    records = json.loads((source/"checkpoints.json").read_text())
    with np.load(source/"neurons.npz") as archive:
        arrays = dict(archive)
    output = ROOT/"bandwidth_motion"
    output.mkdir(exist_ok=True)
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    motions, bandwidths = motion_rows(records, arrays), bandwidth_rows(records, arrays)
    for filename, values in (("motion.json", motions), ("bandwidth.json", bandwidths)):
        (output/filename).write_text(json.dumps(values, indent=2, allow_nan=False)+"\n")
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .18})
    plot_motion(records, figures)
    plot_slope_trajectories(arrays, figures)
    plot_bandwidths(arrays, figures)
    verification = dict(slope_units="h gamma", bandwidth_units="cycles per unit x",
        bandwidth_definition="half-amplitude Fourier bandwidth of |gamma| sech^2(gamma*x)/2 on the whole real line",
        half_amplitude_q=HALF_Q, bandwidth_over_abs_gamma=BANDWIDTH_FACTOR,
        bandwidth_over_abs_h_gamma=BANDWIDTH_FACTOR/H,
        frequency_to_lambda={str(k): H*k/BANDWIDTH_FACTOR for k in (1, 2, 4, 8, 10, 16)},
        trajectories=16, motion_intervals=len(motions), bandwidth_checkpoints=len(bandwidths),
        checks=["Per-update RMS path bounds net displacement for slopes and centers",
                "Saved neuron projections sum to each executed mode coefficient",
                "All evidence serializes without NaN or infinity"],
        source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (source/"checkpoints.json", source/"neurons.npz", Path(__file__))})
    (output/"verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False)+"\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
