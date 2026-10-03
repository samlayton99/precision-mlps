"""Executed errors, detached reference refits, and plots; never generates prose."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.linalg import svd

from . import core, diagnostics, lr_sweep as sweep
from .lr_sweep_run import center_diagnostics, group_name, write_csv, write_json


def reference_refit(g, gamma, x, y, xe, ye, cutoff=1e-12, decomposition=None, centers=None):
    """Detached evaluation uses the common D_ref, never optimizer LR weights."""
    centers = g.centers if centers is None else centers
    if decomposition is None:
        phi = diagnostics.features(x, centers, gamma)
        decomposition = svd(phi*g.d/np.sqrt(len(x)), full_matrices=False, lapack_driver="gesdd")
    u, s, vh = decomposition
    keep = s > cutoff*s[0]
    coefficients = g.d*(vh[keep].T @ ((u[:, keep].T @ (y/np.sqrt(len(x))))/s[keep]))
    train = diagnostics.prediction(x, centers, coefficients, gamma)-y
    evaluated = diagnostics.prediction(xe, centers, coefficients, gamma)-ye
    return dict(cutoff=cutoff, rank=int(keep.sum()), train_mse=float(np.mean(train**2)),
                midpoint_mse=float(np.mean(evaluated**2)), coefficient_l2=float(np.linalg.norm(coefficients)))


@lru_cache(maxsize=6)
def initial_decomposition(width, seed=0):
    g = core.geometry(sweep.WIDTHS[width])
    _, gamma = core.initial_physical(g, seed, "xavier_a_reference")
    x = np.linspace(-1., 1., 16*g.n+1)
    return svd(diagnostics.features(x, g.centers, gamma)*g.d/np.sqrt(len(x)),
               full_matrices=False, lapack_driver="gesdd")


def analyze_group(folder):
    config = json.loads((folder/"configuration.json").read_text())
    if config["samples_per_cell"] != 16:
        raise ValueError("Primary analysis requires the full training grid")
    with (folder/"latest.pkl").open("rb") as stream:
        saved = pickle.load(stream)
    state = saved["state"]
    trace = np.concatenate(saved["histories"])
    if trace.shape != (sweep.STEPS, 9, len(sweep.trace_columns(state["params"]))) or np.any(state["step"] != sweep.STEPS):
        raise ValueError(f"Incomplete group: {folder.name}")
    rows = config["cases"]
    if ("centers" in state["params"]) != (rows[0].get("center_factor", "frozen") != "frozen"):
        raise ValueError("Saved center parameters do not match the declared experiment")
    g = core.geometry(rows[0]["n"])
    x = np.linspace(-1., 1., 16*g.n+1)
    xe = diagnostics.midpoint_grid(32768)
    y, ye = sweep.target(x, rows[0]["target"], np), sweep.target(xe, rows[0]["target"], np)
    seed = rows[0]["seed"]
    c0, gamma0 = core.initial_physical(g, seed, "xavier_a_reference")
    initial_refit = reference_refit(g, gamma0, x, y, xe, ye,
                                  decomposition=initial_decomposition(g.width, seed))
    results, evidence = [], []
    for i, case in enumerate(rows):
        case = {"center_factor":"frozen", "rate_center":0., **case}
        failed = int(state["failed_at"][i])
        row = dict(**case, status="nonfinite" if failed else "complete", failed_at=failed,
                   tail_mse=sweep.tail_score(trace[:,i,0]), final_train_mse=None,
                   final_midpoint_mse=None, final_midpoint_max_error=None,
                   refit_train_mse=None, refit_midpoint_mse=None, refit_rank=None,
                   refit_coefficient_l2=None, initial_refit_midpoint_mse=initial_refit["midpoint_mse"],
                   initial_train_mse=float(np.mean((diagnostics.prediction(x,g.centers,c0,gamma0)-y)**2)),
                   lambda_path=float(state["lambda_path"][i]), lambda_net_rms=None,
                   median_abs_lambda=None, train_reexecution_difference=None)
        row.update({key:None for key in center_diagnostics(g, g.centers)})
        row["center_path_over_h"] = float(state["center_path_over_h"][i]) if "centers" in state["params"] else 0.
        if not failed:
            c, gamma = state["params"]["c"][i], state["params"]["gamma"][i]
            centers = state["params"]["centers"][i] if "centers" in state["params"] else g.centers
            row.update(center_diagnostics(g, centers))
            residual = diagnostics.prediction(xe, centers, c, gamma)-ye
            train = diagnostics.prediction(x, centers, c, gamma)-y
            phi = diagnostics.features(x, centers, gamma)
            decomposition = svd(phi*g.d/np.sqrt(len(x)), full_matrices=False, lapack_driver="gesdd")
            refits = [reference_refit(g, gamma, x, y, xe, ye, cutoff, decomposition, centers)
                      for cutoff in (1e-10, 1e-12, 1e-14)]
            refit = refits[1]
            row.update(final_train_mse=float(trace[-1,i,0]), final_midpoint_mse=float(np.mean(residual**2)),
                final_midpoint_max_error=float(np.max(np.abs(residual))),
                refit_train_mse=refit["train_mse"], refit_midpoint_mse=refit["midpoint_mse"],
                refit_rank=refit["rank"], refit_coefficient_l2=refit["coefficient_l2"],
                lambda_net_rms=float(np.sqrt(np.mean((g.h*(gamma-gamma0))**2))),
                median_abs_lambda=float(np.median(np.abs(g.h*gamma))),
                train_reexecution_difference=float(abs(np.mean(train**2)-trace[-1,i,0])))
            evidence.append(dict(run_id=case["run_id"], initial_refit=initial_refit, final_refits=refits))
        results.append(row)
    write_json(folder/"analysis.json", dict(results=results, refits=evidence,
        source_sha256=config["source_sha256"], scoring_window=[18001,20000], midpoint_points=32768))
    return results


def plot(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9, "axes.grid":True, "grid.alpha":.2})
    output = root/"figures"
    output.mkdir(exist_ok=True)
    colors = plt.get_cmap("tab10").colors
    for optimizer in sweep.BASE:
        fig, axes = plt.subplots(3,3,figsize=(15,10),sharex=True)
        motion, ma = plt.subplots(3,3,figsize=(15,10),sharex=True)
        for row, name in enumerate(sweep.TARGETS):
            for col, width in enumerate(sweep.WIDTHS):
                folder = root/group_name(width,name,optimizer)
                if not (folder/"analysis.json").exists():
                    continue
                trace = np.load(folder/"trace.npz")["values"]
                monitors = json.loads((folder/"monitors.json").read_text())
                for i, (prescription,_,_) in enumerate(sweep.PRESCRIPTIONS):
                    mse = trace[:,i,0].reshape(20,1000).mean(axis=1)
                    axes[row,col].semilogy(np.arange(1,21)*1000,mse,label=prescription,color=colors[i])
                    points = [p for p in monitors if p["prescription"] == prescription]
                    ma[row,col].plot([p["step"] for p in points], [p["abs_lambda_q50"] for p in points],
                                     label=prescription,color=colors[i])
                for ax in (axes[row,col],ma[row,col]):
                    ax.set_title(f"{name}, W={width}")
                    if row == 2:
                        ax.set_xlabel("Updates")
                axes[row,col].set_ylabel("Mean executed MSE (1k window)")
                ma[row,col].set_ylabel("Median |hγ|")
        for figure, panels, label in [(fig,axes,"convergence"),(motion,ma,"bandwidth")]:
            handles, labels = panels[0,0].get_legend_handles_labels()
            figure.legend(handles,labels,loc="lower center",ncol=5,fontsize=8)
            figure.suptitle(f"{optimizer.upper()}: constant physical-rate sweep, seed 0")
            figure.tight_layout(rect=(0,.065,1,.965))
            figure.savefig(output/f"{optimizer}_{label}.png",dpi=170)
            plt.close(figure)
    fig, ax = plt.subplots(figsize=(7,6))
    for optimizer, marker in [("gd","o"),("adam","^")]:
        finite = [r for r in results if r["optimizer"] == optimizer and r["status"] == "complete"]
        ax.scatter([r["refit_midpoint_mse"] for r in finite],
                   [r["final_midpoint_mse"] for r in finite],label=optimizer.upper(),marker=marker,alpha=.65)
    ax.set(xscale="log",yscale="log",xlabel="Detached reference-refit midpoint MSE",
           ylabel="Executed final midpoint MSE",title="Acquired dictionary versus executed accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"executed_vs_refit.png",dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    results = []
    for width in sweep.WIDTHS:
        for name in sweep.TARGETS:
            for optimizer in sweep.BASE:
                folder = args.root/group_name(width,name,optimizer)
                if args.partial and (not (folder/"status.json").exists() or
                                     json.loads((folder/"status.json").read_text())["step"] != sweep.STEPS):
                    continue
                if (folder/"analysis.json").exists():
                    rows = json.loads((folder/"analysis.json").read_text())["results"]
                else:
                    rows = analyze_group(folder)
                results.extend(rows)
                print(f"Analyzed {folder.name}", flush=True)
    if not args.partial and len(results) != 162:
        raise ValueError("Expected all 162 outcomes")
    if results:
        write_csv(args.root/"summary.csv", results)
        write_json(args.root/"summary.json", results)
        plot(args.root, results)


if __name__ == "__main__":
    main()
