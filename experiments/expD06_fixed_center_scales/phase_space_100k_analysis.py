"""Detached checkpoint fits, frequency accounting, and trajectory evidence."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from . import core, diagnostics, lr_sweep as sweep, phase_space_100k as study
from .lr_sweep_run import center_diagnostics, write_csv, write_json

ROOT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales/phase_space_100k")
CUTOFFS = (1e-10, 1e-12, 1e-14)
DISTRIBUTION_STEPS = (1000, 20000, 50000, 100000)


def key(name, arm, seed, step):
    return f"{name}_{arm}_s{seed}_t{step}"


def mode_basis(x, frequencies):
    basis = np.sqrt(2)*np.array([np.sin(2*np.pi*k*x) for k in frequencies]
                               + [np.cos(2*np.pi*k*x) for k in frequencies])
    np.testing.assert_allclose(basis@basis.T/len(x), np.eye(len(basis)), atol=2e-14)
    return basis


def frequency_error(residual, modes, target_coefficients):
    coefficients = modes@residual/len(residual)
    count = len(coefficients)//2
    outside = residual-coefficients@modes
    outside_mse = float(np.mean(outside**2))
    total = float(np.mean(residual**2))
    np.testing.assert_allclose(total, np.dot(coefficients, coefficients)+outside_mse,
                               rtol=1e-10, atol=1e-28)
    return dict(residual_coefficients=coefficients.tolist(),
        relative_amplitude_phase_error=(np.hypot(coefficients[:count], coefficients[count:])
                                        /np.abs(target_coefficients[:count])).tolist(),
        outside_target_modes_mse=outside_mse)


def window_curve(losses, length=2000):
    # Direct local sums avoid cancellation from subtracting long cumulative sums.
    return np.convolve(losses, np.full(length, 1/length), mode="valid")


def refit_coefficients(g, decomposition, y, cutoff):
    u, s, vh = decomposition
    keep = s > cutoff*s[0]
    coefficients = g.d*(vh[keep].T@((u[:,keep].T@(y/np.sqrt(len(y))))/s[keep]))
    return coefficients, int(keep.sum())


def analyze_group(folder, name, seed):
    cfg = json.loads((folder/"configuration.json").read_text())
    assert cfg["source_sha256"] == study.old.source_hash() and cfg["samples"] == 7473
    final = study.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as source:
        trace = source["values"]
        assert tuple(source["columns"]) == sweep.TRACE+sweep.CENTER_TRACE
    assert trace.shape == (100000, 2, 15) and np.all(final["state"]["step"] == 100000)
    np.testing.assert_array_equal(trace, np.concatenate(final["histories"]))
    if name in ("runge", "mixed"):
        original = ROOT.parent/"center_wiggle_20k"/study.ORIGIN/folder.name
        imported = study.read_pickle(folder/"step_020000.pkl")
        historical = study.select_state(study.read_pickle(original/"step_20000.pkl"))
        import jax
        for a,b in zip(jax.tree.leaves(imported),jax.tree.leaves(historical)):
            np.testing.assert_array_equal(a,b)
        with np.load(original/"trace.npz") as source:
            np.testing.assert_array_equal(trace[:20000],source["values"][:,study.INDICES,:])
    g = core.geometry(467)
    x, xe = np.linspace(-1,1,7473), diagnostics.midpoint_grid(32768)
    y, ye = [study.target(grid,name,np) for grid in (x,xe)]
    frequencies = study.FREQUENCIES.get(name)
    modes = mode_basis(xe,frequencies) if frequencies else None
    target_coefficients = modes@ye/len(xe) if modes is not None else None
    records, arrays, endpoints = [], {}, []
    for i, arm in enumerate(study.ARMS):
        curve = window_curve(trace[:,i,0])
        arrays[f"{name}_{arm}_s{seed}_window"] = curve
        hits = {}
        for threshold in (1e-4,1e-6,1e-8,1e-10):
            indices = np.flatnonzero(np.isfinite(curve) & (curve <= threshold))
            hits[str(threshold)] = int(indices[0]+2000) if len(indices) else None
        endpoints.append(dict(target=name, seed=seed, prescription=arm,
            failed_at=int(final["state"]["failed_at"][i]), first_2k_window_below=hits,
            window_20k=float(curve[20000-2000]) if np.isfinite(curve[18000]) else None,
            window_50k=float(curve[50000-2000]) if np.isfinite(curve[48000]) else None,
            window_100k=float(curve[-1]) if np.isfinite(curve[-1]) else None))
    previous = {}
    for step in study.REFIT_STEPS:
        state = study.read_pickle(folder/f"step_{step:06d}.pkl")
        assert np.all(state["step"] == step)
        for i, arm in enumerate(study.ARMS):
            row = dict(target=name, seed=seed, prescription=arm, step=step,
                       failed_at=int(state["failed_at"][i]))
            if row["failed_at"]:
                records.append(row)
                continue
            c, gamma, centers = [np.asarray(state["params"][k][i]) for k in ("c","gamma","centers")]
            phi, phie = [diagnostics.features(grid,centers,gamma) for grid in (x,xe)]
            train_residual, residual = phi@c-y, phie@c-ye
            train_mse = float(np.mean(train_residual**2))
            np.testing.assert_allclose(train_mse,state["mse"][i],rtol=1e-7,atol=1e-20)
            decomposition = svd(phi*g.d/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd")
            refits = []
            for cutoff in CUTOFFS:
                coefficients, rank = refit_coefficients(g,decomposition,y,cutoff)
                # Match the historical chunked evaluation, including its summation order.
                rt = diagnostics.prediction(x,centers,coefficients,gamma)-y
                re = diagnostics.prediction(xe,centers,coefficients,gamma)-ye
                refit = dict(cutoff=cutoff,rank=rank,coefficient_l2=float(np.linalg.norm(coefficients)),
                             train_mse=float(np.mean(rt**2)),midpoint_mse=float(np.mean(re**2)))
                if modes is not None:
                    refit["frequency_error"] = frequency_error(re,modes,target_coefficients)
                refits.append(refit)
            lam = abs(g.h*gamma)
            activity = abs(c[1:])*phie[:,1:].std(axis=0)
            order = np.argsort(lam)
            weights = np.cumsum(activity[order])/activity.sum()
            row.update(executed_train_mse=train_mse,executed_midpoint_mse=float(np.mean(residual**2)),
                refits=refits, window_train_mse=float(trace[max(0,step-2000):step,i,0].mean()) if step else None,
                lambda_quantiles=np.quantile(lam,[0,.1,.5,.9,1]).tolist(),
                activity_weighted_lambda_quantiles=[float(lam[order[min(np.searchsorted(weights,q),len(lam)-1)]])
                                                     for q in (.1,.5,.9)],
                lambda_path=float(state["lambda_path"][i]),
                center_path_over_h=float(state["center_path_over_h"][i]),
                **center_diagnostics(g,centers))
            if arm in previous:
                before_step,before_gamma,before_centers = previous[arm]
                dlam = g.h*(gamma-before_gamma)
                row["motion_since_previous"] = dict(from_step=before_step,
                    delta_lambda_rms=float(np.sqrt(np.mean(dlam*dlam))),
                    fraction_slope_changed_over_1pct=float(np.mean(abs(gamma-before_gamma) > .01*np.maximum(abs(before_gamma),1e-30))),
                    center_delta_over_h_rms=float(np.sqrt(np.mean(((centers-before_centers)/g.h)**2))))
            previous[arm] = (step,gamma,centers)
            stem = key(name,arm,seed,step)
            for field,values in dict(c=c,gamma=gamma,centers=centers,activity=activity).items():
                arrays[stem+"_"+field] = values
            if modes is not None:
                projection = modes@phie/len(xe)
                contributions = projection[:,1:]*c[1:]
                np.testing.assert_allclose(contributions.sum(axis=1)+projection[:,0]*c[0],
                                            modes@(phie@c)/len(xe),atol=1e-13)
                row.update(frequencies=frequencies,target_modes=target_coefficients.tolist(),
                    executed_modes=(projection@c).tolist(),
                    frequency_error=frequency_error(residual,modes,target_coefficients))
                arrays[stem+"_mode_contributions"] = contributions
            records.append(row)
        if step % 20000 == 0:
            print(name,seed,step,"refits verified",flush=True)
    return records,arrays,endpoints


def summarize(records):
    summaries = []
    for name,arm in itertools.product(study.TARGETS,study.ARMS):
        means = {}
        for step in (20000,50000,100000):
            pair = [r for r in records if (r["target"],r["prescription"],r["step"]) == (name,arm,step)]
            assert len(pair) == 2
            means[step] = {field:float(np.mean([r[field] for r in pair])) if not any(r["failed_at"] for r in pair) else None
                          for field in ("executed_midpoint_mse","window_train_mse")}
            means[step]["refit_midpoint_mse"] = float(np.mean([r["refits"][1]["midpoint_mse"] for r in pair])) if not any(r["failed_at"] for r in pair) else None
        speeds = []
        for start,end in ((20000,50000),(50000,100000),(20000,100000)):
            speeds.append(dict(start=start,end=end,decades_per_1000_updates={
                field:float(np.log10(means[start][field]/means[end][field])/((end-start)/1000))
                if means[start][field] is not None and means[end][field] is not None else None
                for field in means[start]}))
        summaries.append(dict(target=name,prescription=arm,checkpoint_means=means,speeds=speeds))
    return summaries


def collect(root):
    output = root/"analysis"
    output.mkdir(exist_ok=True)
    records,arrays,endpoints = [],{},[]
    for name,seed in itertools.product(study.TARGETS,(0,1)):
        cache = output/study.group_name(name,seed)
        json_path = Path(str(cache)+".json")
        npz_path = Path(str(cache)+".npz")
        if json_path.exists() and npz_path.exists():
            saved = json.loads(json_path.read_text())
            group_records,group_endpoints = saved["checkpoints"],saved["endpoints"]
            with np.load(npz_path) as archive:
                group_arrays = dict(archive)
        else:
            group_records,group_arrays,group_endpoints = analyze_group(root/study.RUN/study.group_name(name,seed),name,seed)
            write_json(json_path,dict(checkpoints=group_records,endpoints=group_endpoints))
            np.savez_compressed(npz_path,**group_arrays)
        records.extend(group_records)
        arrays.update(group_arrays)
        endpoints.extend(group_endpoints)
    write_json(output/"checkpoints.json",records)
    write_json(output/"endpoints.json",endpoints)
    write_json(output/"summary.json",summarize(records))
    np.savez_compressed(output/"neurons.npz",**arrays)
    flat = [dict(target=r["target"],seed=r["seed"],prescription=r["prescription"],step=r["step"],
                 executed_midpoint_mse=r.get("executed_midpoint_mse"),window_train_mse=r.get("window_train_mse"),
                 refit_midpoint_mse=r["refits"][1]["midpoint_mse"] if not r["failed_at"] else None,
                 failed_at=r["failed_at"]) for r in records]
    write_csv(output/"checkpoints.csv",flat)
    write_json(output/"verification.json",dict(trajectories=len(endpoints),checkpoints=len(records),
        refits=sum(3 for r in records if not r["failed_at"]),failed_trajectories=sum(r["failed_at"] != 0 for r in endpoints),
        numerical_source_sha256=study.old.source_hash(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        training_points=7473,midpoint_points=32768,cutoffs=CUTOFFS,primary_cutoff=1e-12,
        checks=["Complete saved ages and per-update histories", "Historical 20k states and traces unchanged",
                "Every finite checkpoint training MSE reconstructed", "Fourier basis orthonormal",
                "Neuron projections sum to model projections", "Target-mode plus outside-mode residual energy equals total"]))
    return records,arrays,endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    collect(args.root)


if __name__ == "__main__":
    main()
