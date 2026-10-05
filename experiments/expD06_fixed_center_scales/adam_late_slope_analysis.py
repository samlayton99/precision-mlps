"""Inspect late h^-2 slope motion and refit saved intermediate dictionaries."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.linalg import svd

from . import core, diagnostics, lr_sweep as sweep
from .lr_sweep_analysis import reference_refit
from .lr_sweep_run import write_csv, write_json

PARENT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales")
ROOT = PARENT / "center_wiggle_20k/center-wiggle-20k-v1"
BASELINE = PARENT / "lr_sweep_20k/xavier-20k-v1"
OUTPUT = PARENT / "center_wiggle_20k/adam_center_analysis/late_slopes"


def read_state(folder, step):
    with (folder / f"step_{step:05d}.pkl").open("rb") as stream:
        state = pickle.load(stream)
    assert np.all(state["step"] == step) and not np.any(state["failed_at"])
    for name in ("params", "gradient", "m", "v"):
        assert all(np.all(np.isfinite(value)) for value in state[name].values())
    return state


def next_gamma_step(state, i, rate):
    gradient = state["gradient"]["gamma"][i]
    age = state["step"][i] + 1
    m = .9 * state["m"]["gamma"][i] + .1 * gradient
    v = .999 * state["v"]["gamma"][i] + .001 * gradient**2
    return -rate * (m / (1 - .9**age)) / (np.sqrt(v / (1 - .999**age)) + 1e-8)


def late_motion():
    cases = [r for r in json.loads((ROOT / "summary.json").read_text())
             if r["optimizer"] == "adam" and r["slope_power"] == 2]
    assert len(cases) == 288
    records = []
    for group in sorted({r["source_group"] for r in cases}):
        selected = [r for r in cases if r["source_group"] == group]
        folder = (BASELINE if selected[0]["reused"] else ROOT) / group
        before, after = [read_state(folder, step) for step in (10000, 20000)]
        with np.load(folder / "trace.npz") as saved:
            trace, columns = saved["values"], list(saved["columns"])
        assert trace.shape[:2] == (20000, 9) and np.all(np.isfinite(trace))
        for case in selected:
            i, h = case["row"] - 1, case["h"]
            a, b = [h * s["params"]["gamma"][i] for s in (before, after)]
            net = float(np.sqrt(np.mean((b - a)**2)))
            path = float(trace[10000:, i, columns.index("delta_lambda_rms")].sum())
            assert net <= path + 1e-12
            row = {k: case[k] for k in ("run_id", "width", "target", "seed", "row",
                "prescription", "center_factor", "source_group", "median_abs_lambda")}
            for step, value in ((10000, a), (20000, b)):
                for q in (10, 50, 90):
                    row[f"lambda_q{q}_{step}"] = float(np.quantile(np.abs(value), q / 100))
            np.testing.assert_allclose(row["lambda_q50_20000"], case["median_abs_lambda"], rtol=1e-13)
            for end in (10000, 12000, 14000, 16000, 18000, 20000):
                row[f"mse_window_ending_{end}"] = float(trace[end-2000:end, i, 0].mean())
                row[f"delta_lambda_rms_window_ending_{end}"] = float(
                    trace[end-2000:end, i, columns.index("delta_lambda_rms")].mean())
            np.testing.assert_allclose(row["mse_window_ending_20000"], case["tail_mse"], rtol=1e-13)
            step = next_gamma_step(after, i, case["rate_gamma"])
            gradient = after["gradient"]["gamma"][i]
            row.update(lambda_net_rms_10k_to_20k=net, lambda_path_10k_to_20k=path,
                net_over_path=net / path,
                broadened_over_one_percent=float(np.mean(np.abs(b) < .99 * np.abs(a))),
                sharpened_over_one_percent=float(np.mean(np.abs(b) > 1.01 * np.abs(a))),
                final_window_epsilon_gamma_fraction=float(trace[-2000:, i, columns.index("epsilon_gamma_fraction")].mean()),
                next_gamma_predicted_descent=-float(gradient @ step),
                next_gamma_alignment=-float(gradient @ step) / (np.linalg.norm(gradient) * np.linalg.norm(step)))
            records.append(row)
    return records


def focal_dictionaries():
    g = core.geometry(sweep.WIDTHS[512])
    x = np.linspace(-1, 1, 16 * g.n + 1)
    xe = diagnostics.midpoint_grid(32768)
    results, neurons, histories = [], [], []
    for target, seed in itertools.product(("runge", "mixed"), (0, 1)):
        folder = ROOT / f"W512_{target}_adam_s{seed}_centers_sqrt_h"
        states = {step: read_state(folder, step) for step in (10000, 20000)}
        y, ye = sweep.target(x, target, np), sweep.target(xe, target, np)
        with np.load(folder / "trace.npz") as saved:
            mse = saved["values"][:, 4, 0]
        histories += [dict(target=target, seed=seed, step=end,
                           mse=float(mse[end-500:end].mean())) for end in range(500, 20001, 500)]
        neurons += [dict(target=target, seed=seed, neuron=j,
                        lambda_10000=float(g.h * states[10000]["params"]["gamma"][4, j]),
                        lambda_20000=float(g.h * states[20000]["params"]["gamma"][4, j]))
                    for j in range(g.width)]
        saved_refits = json.loads((folder / "analysis.json").read_text())["refits"]
        saved_endpoint = next(r["final_refits"] for r in saved_refits
                              if r["run_id"] == f"W512_{target}_adam_h_inv_h2_s{seed}_centers_sqrt_h")
        for slope_step, center_step in itertools.product((10000, 20000), repeat=2):
            gamma = states[slope_step]["params"]["gamma"][4]
            centers = states[center_step]["params"]["centers"][4]
            phi = diagnostics.features(x, centers, gamma)
            decomposition = svd(phi * g.d / np.sqrt(len(x)), full_matrices=False, lapack_driver="gesdd")
            refits = [reference_refit(g, gamma, x, y, xe, ye, cutoff, decomposition, centers)
                      for cutoff in (1e-10, 1e-12, 1e-14)]
            row = dict(target=target, seed=seed, width=512, prescription="h_inv_h2",
                       center_factor="sqrt_h", slope_step=slope_step, center_step=center_step, refits=refits)
            if slope_step == center_step:
                state = states[slope_step]
                c = state["params"]["c"][4]
                residual = phi @ c - y
                u, singular, _ = decomposition
                retained = u[:, singular > 1e-12 * singular[0]]
                perpendicular = residual - retained @ (retained.T @ residual)
                distance = x[:, None] - centers
                exp = np.exp(-2 * np.abs(distance * gamma))
                jacobian = c[1:] * distance * (4 * exp / (1 + exp)**2)
                gradient = jacobian.T @ residual / len(x)
                perpendicular_gradient = jacobian.T @ perpendicular / len(x)
                np.testing.assert_allclose(gradient, state["gradient"]["gamma"][4], rtol=2e-5, atol=1e-16)
                np.testing.assert_allclose(np.mean(residual**2), state["mse"][4], rtol=1e-10)
                delta = next_gamma_step(state, 4, .001 / g.h**2)
                losses = [np.mean((diagnostics.features(x, centers, gamma + scale * delta) @ c - y)**2) / 2
                          for scale in (-.1, .1)]
                finite_difference = (losses[1] - losses[0]) / .2
                np.testing.assert_allclose(finite_difference, gradient @ delta, rtol=2e-4, atol=1e-17)
                row.update(endpoint_train_mse=float(np.mean(residual**2)),
                    perpendicular_residual_fraction=float(perpendicular @ perpendicular / (residual @ residual)),
                    next_gamma_predicted_descent=-float(gradient @ delta),
                    next_gamma_perpendicular_descent=-float(perpendicular_gradient @ delta),
                    next_gamma_perpendicular_alignment=-float(perpendicular_gradient @ delta)
                        / (np.linalg.norm(perpendicular_gradient) * np.linalg.norm(delta)),
                    directional_derivative_difference=float(finite_difference - gradient @ delta))
            if slope_step == center_step == 20000:
                for fit, saved in zip(refits, saved_endpoint):
                    np.testing.assert_allclose(fit["midpoint_mse"], saved["midpoint_mse"], rtol=1e-10)
            results.append(row)
        print("Refitted saved dictionaries", target, seed, flush=True)
    return results, neurons, histories


def summarize(records):
    settings = []
    for width, target, row, factor in itertools.product((256, 512, 1024),
            ("sine", "mixed", "runge"), (4, 5, 8, 9), ("frozen", "h", "sqrt_h", "one")):
        pair = [r for r in records if (r["width"], r["target"], r["row"], r["center_factor"])
                == (width, target, row, factor)]
        assert len(pair) == 2
        ratios = [r["mse_window_ending_20000"] / r["mse_window_ending_18000"] for r in pair]
        settings.append(dict(width=width, target=target, row=row, center_factor=factor,
            improves_both=max(ratios) < 1, worsens_both=min(ratios) > 1,
            seed_ratios=ratios))
    return dict(outcomes=len(records), settings=len(settings),
        late_window_comparisons= settings,
        positive_next_gamma_descent=sum(r["next_gamma_predicted_descent"] > 0 for r in records),
        median_broadened_fraction=float(np.median([r["broadened_over_one_percent"] for r in records])),
        median_sharpened_fraction=float(np.median([r["sharpened_over_one_percent"] for r in records])),
        median_net_over_path=float(np.median([r["net_over_path"] for r in records])))


def plot(neurons, histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, target in enumerate(("runge", "mixed")):
        for seed in (0, 1):
            curve = [r for r in histories if r["target"] == target and r["seed"] == seed and r["step"] >= 10000]
            axes[0, col].semilogy([r["step"] for r in curve], [r["mse"] for r in curve], label=f"Seed {seed}")
            values = [r for r in neurons if r["target"] == target and r["seed"] == seed]
            axes[1, col].scatter([abs(r["lambda_10000"]) for r in values],
                                 [abs(r["lambda_20000"]) for r in values], s=10, alpha=.45, label=f"Seed {seed}")
        limit = max(abs(r[key]) for r in neurons if r["target"] == target
                    for key in ("lambda_10000", "lambda_20000")) * 1.05
        axes[1, col].plot((0, limit), (0, limit), "k--", lw=.8)
        axes[1, col].set(xlim=(0, limit), ylim=(0, limit), xlabel="Neuron |hγ| at 10k", ylabel="Neuron |hγ| at 20k")
        axes[1, col].set_aspect("equal", adjustable="box")
        axes[0, col].set(title=target, xlabel="Updates", ylabel="Training MSE (500-update mean)")
        axes[0, col].legend()
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
    fig.suptitle("Adam W=512, readout factor h, slope factor 1/h², center factor √h\n"
                 "Below the dashed line: broader; above: sharper")
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(OUTPUT / "late_motion.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = late_motion()
    refits, neurons, histories = focal_dictionaries()
    summary = summarize(records)
    for name, data in (("motion", records), ("focal_refits", refits), ("neurons", neurons),
                       ("histories", histories), ("summary", summary)):
        write_json(OUTPUT / f"{name}.json", data)
        if name in ("motion", "neurons", "histories"):
            write_csv(OUTPUT / f"{name}.csv", data)
    plot(neurons, histories)
    write_json(OUTPUT / "verification.json", dict(complete=True, outcomes=len(records),
        focal_dictionaries=len(refits), cutoff_records=sum(len(r["refits"]) for r in refits),
        checks=["Finite completed checkpoints", "Net slope motion bounded by accumulated path",
                "Final-window scores and slope medians match previous summaries",
                "Focal gradients and losses reconstruct saved state",
                "Focal slope directional derivatives match central differences",
                "All endpoint refit cutoffs reproduce original results"]))
    print("Late slope analysis complete", flush=True)


if __name__ == "__main__":
    main()
