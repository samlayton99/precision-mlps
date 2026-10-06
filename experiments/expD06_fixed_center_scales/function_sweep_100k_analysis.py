"""Detached fits and target-resolved evidence for the function study."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from . import function_sweep_100k as study, diagnostics
from .base_lr_100k_analysis import IDENTITY, block_prediction, scores, weighted_quantiles
from .lr_sweep_run import center_diagnostics, write_csv, write_json
from .phase_space_100k_analysis import CUTOFFS, mode_basis, refit_coefficients

ROOT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales/function_sweep_100k")


def frequency_error(residual, modes, target_coefficients):
    coefficients = modes@residual/len(residual)
    count = len(coefficients)//2
    amplitude = np.hypot(target_coefficients[:count],target_coefficients[count:])
    if np.any(amplitude <= 0):
        raise ValueError("Each target frequency must have nonzero amplitude")
    outside = residual-coefficients@modes
    outside_mse = float(np.mean(outside**2))
    np.testing.assert_allclose(np.mean(residual**2),np.dot(coefficients,coefficients)+outside_mse,
                               rtol=1e-10,atol=1e-28)
    return dict(residual_coefficients=coefficients.tolist(),
        relative_amplitude_phase_error=(np.hypot(coefficients[:count],coefficients[count:])/amplitude).tolist(),
        outside_target_modes_mse=outside_mse)


def paired_scores(endpoints):
    summaries = []
    for name in study.TARGETS:
        cases = {(r["setting"],r["seed"]):r for r in endpoints if r["target"]==name}
        assert set(cases)=={(arm,seed) for arm in ("A","C") for seed in (0,1)}
        for age in (20,50,100):
            values = {(arm,seed):r[f"window_{age}k"] for (arm,seed),r in cases.items()}
            row = dict(target=name,step=age*1000)
            for arm in ("A","C"):
                pair = [values[arm,seed] for seed in (0,1)]
                row[f"{arm}_seed0"] = pair[0]
                row[f"{arm}_seed1"] = pair[1]
                row[f"{arm}_mean"] = float(np.mean(pair)) if all(v is not None for v in pair) else None
            for seed in (0,1):
                a,c = values["A",seed],values["C",seed]
                row[f"A_over_C_seed{seed}"] = a/c if a is not None and c is not None else None
            row["A_over_C_means"] = row["A_mean"]/row["C_mean"] if row["A_mean"] is not None and row["C_mean"] is not None else None
            summaries.append(row)
    return summaries


def audit_origin(root, folder, cfg, trace):
    import jax
    lineages = json.loads((folder/"lineage.json").read_text())
    assert len(lineages)==len(cfg["cases"])
    parents = {study.base.RUN:"base_lr_100k",study.prior.RUN:"phase_space_100k",study.prior.ORIGIN:"center_wiggle_20k"}
    for i,(row,lineage) in enumerate(zip(cfg["cases"],lineages)):
        assert row["run_id"]==lineage["run_id"]
        if not row["resume_from"]:
            continue
        source = root.parent/parents[row["origin_run"]]/lineage["source_run"]/lineage["source_group"]
        assert hashlib.sha256((source/"latest.pkl").read_bytes()).hexdigest()==lineage["source_latest_sha256"]
        source_state = study.prior.read_pickle(source/"latest.pkl")["state"]
        checkpoint = study.prior.read_pickle(folder/f"step_{row['resume_from']:06d}.pkl")
        for a,b in zip(jax.tree.leaves(study.base.selected(checkpoint,i)),
                       jax.tree.leaves(study.base.selected(source_state,lineage["source_index"]))):
            np.testing.assert_array_equal(a,b)
        with np.load(source/"trace.npz") as original:
            np.testing.assert_array_equal(trace[:row["resume_from"],i,:],original["values"][:,lineage["source_index"],:])


def analyze_group(root, group):
    root = Path(root)
    folder,output = root/study.RUN/group,root/"analysis"/group
    output.parent.mkdir(parents=True,exist_ok=True)
    json_path,npz_path = output.with_suffix(".json"),output.with_suffix(".npz")
    cfg = json.loads((folder/"configuration.json").read_text())
    provenance = dict(analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        latest_sha256=hashlib.sha256((folder/"latest.pkl").read_bytes()).hexdigest())
    if json_path.exists() and npz_path.exists():
        cached = json.loads(json_path.read_text())
        if cached["provenance"]==provenance:
            return group
    assert cfg["source_sha256"]==study.old.source_hash() and cfg["samples"]==7473
    expected = [r for r in study.manifest() if r["group"]==group]
    assert cfg["cases"]==expected
    final = study.prior.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as source:
        trace = source["values"]
        assert tuple(source["columns"])==study.sweep.TRACE+study.sweep.CENTER_TRACE
    np.testing.assert_array_equal(trace,np.concatenate(final["histories"]))
    assert trace.shape[1:]==(len(expected),15)
    assert np.all(final["state"]["step"]==len(trace))
    audit_origin(root,folder,cfg,trace)
    name = expected[0]["target"]
    g,initial,_,_ = study.setup(name,expected[0]["seed"])
    with np.load(folder/"initial.npz") as saved:
        for field,value in initial.items():
            np.testing.assert_array_equal(saved[field],np.asarray(value))
        for i,row in enumerate(expected):
            rates = study.base.physical_rates(g,.001,row["prescription"],"sqrt_h")
            for field,value in zip(("rate_c","rate_gamma","rate_center"),rates):
                np.testing.assert_array_equal(saved[field][i],value)
    x,xe,xf = np.linspace(-1,1,7473),diagnostics.midpoint_grid(32768),diagnostics.midpoint_grid(65536)
    y,ye,yf = [study.target(grid,name,np) for grid in (x,xe,xf)]
    frequencies = study.FREQUENCIES.get(name)
    modes = mode_basis(xe,frequencies) if frequencies else None
    target_modes = modes@ye/len(xe) if modes is not None else None
    records,arrays,endpoints,previous = [],{},[],{}
    for i,row in enumerate(expected):
        result,curve = scores(row,trace[:,i,:],int(final["state"]["failed_at"][i]))
        endpoints.append(result)
        arrays[row["run_id"]+"_window"] = curve
    for age in study.REFIT_STEPS:
        path = folder/f"step_{age:06d}.pkl"
        state = study.prior.read_pickle(path) if path.exists() else None
        for i,case in enumerate(expected):
            row = {k:case[k] for k in IDENTITY}
            failure = int(final["state"]["failed_at"][i])
            row.update(step=age,failed_at=failure if failure and age>=failure else 0)
            if row["failed_at"]:
                records.append(row)
                continue
            assert state is not None and int(state["step"][i])==age
            stem = f"{case['run_id']}_t{age}"
            c,gamma,centers = [np.asarray(state["params"][k][i]) for k in ("c","gamma","centers")]
            phi,phie = [diagnostics.features(grid,centers,gamma) for grid in (x,xe)]
            train_residual,residual = phi@c-y,phie@c-ye
            train_mse = float(np.mean(train_residual**2))
            np.testing.assert_allclose(train_mse,state["mse"][i],rtol=1e-7,atol=1e-20)
            arrays[stem+"_executed_residual"] = residual
            phif = diagnostics.features(xf,centers,gamma) if age==study.STEPS else None
            if phif is not None:
                row["executed_fine_midpoint_mse"] = float(np.mean((phif@c-yf)**2))
            decomposition = svd(phi*g.d/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd")
            refits = []
            for cutoff in CUTOFFS:
                coefficients,rank = refit_coefficients(g,decomposition,y,cutoff)
                rt,re = block_prediction(phi,coefficients)-y,block_prediction(phie,coefficients)-ye
                fit = dict(cutoff=cutoff,rank=rank,coefficient_l2=float(np.linalg.norm(coefficients)),
                    train_mse=float(np.mean(rt**2)),midpoint_mse=float(np.mean(re**2)))
                if cutoff==1e-12:
                    arrays[stem+"_refit_residual"] = re
                    arrays[stem+"_refit_c"] = coefficients
                if phif is not None:
                    fit["fine_midpoint_mse"] = float(np.mean((block_prediction(phif,coefficients)-yf)**2))
                    fit["fine_over_coarse"] = fit["fine_midpoint_mse"]/fit["midpoint_mse"]
                if modes is not None:
                    fit["frequency_error"] = frequency_error(re,modes,target_modes)
                refits.append(fit)
            lam,activity = abs(g.h*gamma),abs(c[1:])*phie[:,1:].std(axis=0)
            row.update(executed_train_mse=train_mse,executed_midpoint_mse=float(np.mean(residual**2)),
                refits=refits,window_train_mse=float(trace[max(0,age-2000):age,i,0].mean()) if age else None,
                lambda_quantiles=np.quantile(lam,[0,.1,.5,.9,1]).tolist(),
                activity_weighted_lambda_quantiles=weighted_quantiles(lam,activity),
                lambda_path=float(state["lambda_path"][i]),center_path_over_h=float(state["center_path_over_h"][i]),
                **center_diagnostics(g,centers))
            if phif is not None:
                row["executed_fine_over_coarse"] = row["executed_fine_midpoint_mse"]/row["executed_midpoint_mse"]
            if i in previous:
                before,old_gamma,old_centers = previous[i]
                row["motion_since_previous"] = dict(start=before,
                    slope_net_rms=float(np.sqrt(np.mean((g.h*(gamma-old_gamma))**2))),
                    center_net_over_h_rms=float(np.sqrt(np.mean(((centers-old_centers)/g.h)**2))),
                    fraction_slope_magnitude_changed_over_10pct=float(np.mean(abs(abs(gamma)-abs(old_gamma))>.1*np.maximum(abs(old_gamma),1e-12))))
            previous[i] = age,gamma,centers
            for field,values in dict(c=c,gamma=gamma,centers=centers,activity=activity).items():
                arrays[stem+"_"+field] = values
            if modes is not None:
                projection = modes@phie/len(xe)
                contributions = projection[:,1:]*c[1:]
                np.testing.assert_allclose(contributions.sum(axis=1)+projection[:,0]*c[0],modes@(phie@c)/len(xe),atol=1e-12)
                row.update(frequencies=list(frequencies),target_modes=target_modes.tolist(),
                    executed_modes=(projection@c).tolist(),frequency_error=frequency_error(residual,modes,target_modes))
                arrays[stem+"_mode_contributions"] = contributions
            records.append(row)
        if age in (20000,100000):
            print(group,age,"refits verified",flush=True)
    for endpoint in endpoints:
        identity = endpoint["run_id"]
        endpoint["net_motion_intervals"] = []
        for begin,end in ((0,1000),(1000,20000),(20000,50000),(50000,100000),(95000,100000),(20000,100000)):
            a,b = f"{identity}_t{begin}",f"{identity}_t{end}"
            if b+"_gamma" not in arrays or a+"_gamma" not in arrays:
                continue
            ga,gb,xa,xb = [arrays[key] for key in (a+"_gamma",b+"_gamma",a+"_centers",b+"_centers")]
            endpoint["net_motion_intervals"].append(dict(start=begin,end=end,
                slope_net_rms=float(np.sqrt(np.mean((g.h*(gb-ga))**2))),
                slope_magnitude_net_rms=float(np.sqrt(np.mean((g.h*(abs(gb)-abs(ga)))**2))),
                center_net_over_h_rms=float(np.sqrt(np.mean(((xb-xa)/g.h)**2))),
                fraction_slope_magnitude_changed_over_10pct=float(np.mean(abs(abs(gb)-abs(ga))>.1*np.maximum(abs(ga),1e-12)))))
    write_json(json_path,dict(provenance=provenance,checkpoints=records,endpoints=endpoints))
    np.savez_compressed(npz_path,**arrays)
    print(group,"verified",flush=True)
    return group


def collect(root,workers=2):
    root = Path(root)
    groups = list(dict.fromkeys(r["group"] for r in study.manifest()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),groups))
    records,endpoints = [],[]
    for group in groups:
        saved = json.loads((root/"analysis"/f"{group}.json").read_text())
        records.extend(saved["checkpoints"])
        endpoints.extend(saved["endpoints"])
    assert len(endpoints)==len({r["run_id"] for r in endpoints})==64
    out = root/"analysis"
    paired = paired_scores(endpoints)
    for filename,rows in (("checkpoints",records),("endpoints",endpoints),("paired_scores",paired)):
        write_json(out/f"{filename}.json",rows)
    write_csv(out/"paired_scores.csv",paired)
    write_csv(out/"checkpoints.csv",[{**{k:r[k] for k in IDENTITY},"step":r["step"],"failed_at":r["failed_at"],
        "executed_midpoint_mse":r.get("executed_midpoint_mse"),
        "refit_midpoint_mse":r["refits"][1]["midpoint_mse"] if not r["failed_at"] else None} for r in records])
    sampling = [{**{k:r[k] for k in IDENTITY},"executed_fine_over_coarse":r["executed_fine_over_coarse"],
        **{f"refit_{f['cutoff']:.0e}_fine_over_coarse":f["fine_over_coarse"] for f in r["refits"]}}
        for r in records if r["step"]==study.STEPS and not r["failed_at"]]
    write_csv(out/"sampling.csv",sampling)
    verification = dict(trajectories=len(endpoints),checkpoints=len(records),
        completed=sum(not r["failed_at"] for r in endpoints),failed=sum(bool(r["failed_at"]) for r in endpoints),
        refits=sum(len(r.get("refits",[])) for r in records),training_points=7473,midpoint_points=32768,
        terminal_fine_points=65536,cutoffs=CUTOFFS,primary_cutoff=1e-12,
        numerical_source_sha256=study.old.source_hash(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checks=["Exact case matrix, paired initialization and rate arrays","Complete traces and imported source states",
                "Checkpoint training-loss reconstruction","Phase-invariant frequency errors and residual energy closure",
                "Per-neuron contribution sums","Two-seed paired comparisons","Terminal midpoint sampling sensitivity"])
    write_json(out/"verification.json",verification)
    print(json.dumps(verification),flush=True)
    return records,endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--group")
    args = parser.parse_args()
    if args.group:
        if args.group not in {r["group"] for r in study.manifest()}:
            raise ValueError("Unknown campaign group")
        analyze_group(args.root,args.group)
    else:
        collect(args.root,args.workers)


if __name__ == "__main__":
    main()
