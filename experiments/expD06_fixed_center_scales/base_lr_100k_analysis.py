"""Audit, score, and refit the base-rate campaign; numerical artifacts only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from . import base_lr_100k as study, diagnostics
from .lr_sweep_run import center_diagnostics, write_csv, write_json
from .phase_space_100k_analysis import CUTOFFS, frequency_error, mode_basis, refit_coefficients, window_curve

ROOT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales/base_lr_100k")
IDENTITY = ("run_id","target","seed","setting","base_lr","prescription","center_factor")


def block_prediction(features, coefficients):
    # Preserve the historical 4096-row summation shape without rebuilding tanh.
    return np.concatenate([features[i:i+4096]@coefficients for i in range(0,len(features),4096)])


def weighted_quantiles(values, weights):
    if not weights.sum():
        return None
    order = np.argsort(values)
    indices = np.minimum(np.searchsorted(np.cumsum(weights[order])/weights.sum(),(.1,.5,.9)),len(values)-1)
    return values[order[indices]].tolist()


def scores(row, values, failed_at):
    losses = values[:,0]
    if not failed_at:
        assert len(losses) == study.STEPS and np.all(np.isfinite(values))
    else:
        assert np.all(np.isfinite(values[:failed_at-1]))
        assert np.all(np.isnan(values[failed_at-1:]))
    curve = window_curve(losses) if len(losses) >= 2000 else np.empty(0)
    result = {k:row[k] for k in IDENTITY}
    result.update(failed_at=failed_at,recorded_updates=len(losses))
    for age in (20000,50000,100000):
        result[f"window_{age//1000}k"] = float(curve[age-2000]) if age<=len(losses) and (not failed_at or age<failed_at) else None
    result["first_2k_window_below"] = {}
    for level in (1e-4,1e-6,1e-8,1e-10):
        hits = np.flatnonzero(np.isfinite(curve)&(curve<=level))
        result["first_2k_window_below"][str(level)] = int(hits[0]+2000) if len(hits) else None
    result["travel_intervals"] = []
    for begin,end in ((0,100),(100,1000),(1000,20000),(20000,50000),(50000,100000),(95000,100000)):
        if end <= len(losses) and (not failed_at or end<failed_at):
            result["travel_intervals"].append(dict(start=begin,end=end,
                slope_path=float(values[begin:end,2].sum()),
                center_path_over_h=float(values[begin:end,10].sum()),
                readout_path_over_alpha=float(values[begin:end,1].sum())))
    return result,curve


def rankings(endpoints):
    paired, selected = [], []
    for name,(setting,_,_) in itertools.product(study.TARGETS,study.SETTINGS):
        candidates = []
        for rate in study.BASE_RATES:
            pair = sorted([r for r in endpoints if (r["target"],r["setting"],r["base_lr"]) == (name,setting,rate)],key=lambda r:r["seed"])
            assert len(pair)==2 and [r["seed"] for r in pair]==[0,1]
            eligible = all(not r["failed_at"] and r["recorded_updates"]==study.STEPS for r in pair)
            row = dict(target=name,setting=setting,base_lr=rate,eligible=eligible,
                seed0_window_100k=pair[0]["window_100k"],seed1_window_100k=pair[1]["window_100k"])
            for age in (20,50,100):
                values = [r[f"window_{age}k"] for r in pair]
                row[f"mean_window_{age}k"] = float(np.mean(values)) if all(v is not None for v in values) else None
            paired.append(row)
            if eligible:
                candidates.append(row)
        if candidates:
            best = min(candidates,key=lambda r:(r["mean_window_100k"],r["base_lr"]))
            anchor = next(r for r in paired if (r["target"],r["setting"],r["base_lr"])==(name,setting,.001))
            selected.append({**best,"boundary":best["base_lr"] in (study.BASE_RATES[0],study.BASE_RATES[-1]),
                "anchor_mean_window_100k":anchor["mean_window_100k"],
                "anchor_over_selected":anchor["mean_window_100k"]/best["mean_window_100k"] if anchor["eligible"] else None})
        else:
            selected.append(dict(target=name,setting=setting,base_lr=None,eligible=False,
                seed0_window_100k=None,seed1_window_100k=None,mean_window_20k=None,
                mean_window_50k=None,mean_window_100k=None,boundary=None,
                anchor_mean_window_100k=None,anchor_over_selected=None))
    return paired,selected


def audit_origin(root, folder, cfg, trace):
    import jax
    lineages = json.loads((folder/"lineage.json").read_text())
    for i,(row,lineage) in enumerate(zip(cfg["cases"],lineages)):
        assert row["run_id"] == lineage["run_id"]
        if not row["resume_from"]:
            continue
        parent = "phase_space_100k" if row["resume_from"]==study.STEPS else "center_wiggle_20k"
        source = root.parent/parent/lineage["source_run"]/lineage["source_group"]
        assert hashlib.sha256((source/"latest.pkl").read_bytes()).hexdigest()==lineage["source_latest_sha256"]
        source_state = study.prior.read_pickle(source/"latest.pkl")["state"]
        checkpoint = study.prior.read_pickle(folder/f"step_{row['resume_from']:06d}.pkl")
        for a,b in zip(jax.tree.leaves(study.selected(checkpoint,i)),
                       jax.tree.leaves(study.selected(source_state,lineage["source_index"]))):
            np.testing.assert_array_equal(a,b)
        with np.load(source/"trace.npz") as original:
            np.testing.assert_array_equal(trace[:row["resume_from"],i,:],original["values"][:,lineage["source_index"],:])


def analyze_group(root, group):
    root = Path(root)
    folder = root/study.RUN/group
    output = root/"analysis"/group
    output.parent.mkdir(parents=True,exist_ok=True)
    json_path,npz_path = output.with_suffix(".json"),output.with_suffix(".npz")
    cfg = json.loads((folder/"configuration.json").read_text())
    provenance = dict(analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        latest_sha256=hashlib.sha256((folder/"latest.pkl").read_bytes()).hexdigest())
    if json_path.exists() and npz_path.exists():
        cached = json.loads(json_path.read_text())
        if cached["provenance"] == provenance:
            return group
    assert cfg["source_sha256"] == study.old.source_hash() and cfg["samples"]==7473
    expected = [r for r in study.manifest() if r["group"]==group]
    assert cfg["cases"] == expected
    final = study.prior.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as source:
        trace = source["values"]
        assert tuple(source["columns"]) == study.sweep.TRACE+study.sweep.CENTER_TRACE
    np.testing.assert_array_equal(trace,np.concatenate(final["histories"]))
    assert trace.shape[1:] == (len(expected),15)
    assert np.all(final["state"]["step"]==len(trace))
    audit_origin(root,folder,cfg,trace)
    g,initial,_,_ = study.prior.setup(expected[0]["target"],expected[0]["seed"])
    with np.load(folder/"initial.npz") as saved:
        for field,value in initial.items():
            np.testing.assert_array_equal(saved[field],np.asarray(value))
        for i,row in enumerate(expected):
            rates = study.physical_rates(g,row["base_lr"],row["prescription"],row["center_factor"])
            for field,value in zip(("rate_c","rate_gamma","rate_center"),rates):
                np.testing.assert_array_equal(saved[field][i],value)
    x,xe = np.linspace(-1,1,7473),diagnostics.midpoint_grid(32768)
    name = expected[0]["target"]
    y,ye = [study.prior.target(grid,name,np) for grid in (x,xe)]
    frequencies = study.prior.FREQUENCIES.get(name)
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
            c,gamma,centers = [np.asarray(state["params"][k][i]) for k in ("c","gamma","centers")]
            phi,phie = [diagnostics.features(grid,centers,gamma) for grid in (x,xe)]
            train_residual,residual = phi@c-y,phie@c-ye
            train_mse = float(np.mean(train_residual**2))
            np.testing.assert_allclose(train_mse,state["mse"][i],rtol=1e-7,atol=1e-20)
            decomposition = svd(phi*g.d/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd")
            refits = []
            for cutoff in CUTOFFS:
                coefficients,rank = refit_coefficients(g,decomposition,y,cutoff)
                rt,re = block_prediction(phi,coefficients)-y,block_prediction(phie,coefficients)-ye
                fit = dict(cutoff=cutoff,rank=rank,coefficient_l2=float(np.linalg.norm(coefficients)),
                    train_mse=float(np.mean(rt**2)),midpoint_mse=float(np.mean(re**2)))
                if modes is not None:
                    fit["frequency_error"] = frequency_error(re,modes,target_modes)
                refits.append(fit)
            lam = abs(g.h*gamma)
            activity = abs(c[1:])*phie[:,1:].std(axis=0)
            row.update(executed_train_mse=train_mse,executed_midpoint_mse=float(np.mean(residual**2)),
                refits=refits,window_train_mse=float(trace[max(0,age-2000):age,i,0].mean()) if age else None,
                lambda_quantiles=np.quantile(lam,[0,.1,.5,.9,1]).tolist(),
                activity_weighted_lambda_quantiles=weighted_quantiles(lam,activity),
                lambda_path=float(state["lambda_path"][i]),center_path_over_h=float(state["center_path_over_h"][i]),
                **center_diagnostics(g,centers))
            if i in previous:
                before,old_gamma,old_centers = previous[i]
                row["motion_since_previous"] = dict(start=before,
                    slope_net_rms=float(np.sqrt(np.mean((g.h*(gamma-old_gamma))**2))),
                    center_net_over_h_rms=float(np.sqrt(np.mean(((centers-old_centers)/g.h)**2))),
                    fraction_slope_magnitude_changed_over_10pct=float(np.mean(abs(abs(gamma)-abs(old_gamma))>.1*np.maximum(abs(old_gamma),1e-12))))
            previous[i] = age,gamma,centers
            stem = f"{case['run_id']}_t{age}"
            for field,values in dict(c=c,gamma=gamma,centers=centers,activity=activity).items():
                arrays[stem+"_"+field] = values
            if modes is not None:
                projection = modes@phie/len(xe)
                contributions = projection[:,1:]*c[1:]
                np.testing.assert_allclose(contributions.sum(axis=1)+projection[:,0]*c[0],modes@(phie@c)/len(xe),atol=1e-12)
                row.update(frequencies=list(frequencies),target_modes=target_modes.tolist(),
                    frequency_error=frequency_error(residual,modes,target_modes))
                arrays[stem+"_mode_contributions"] = contributions
            records.append(row)
    for endpoint in endpoints:
        identity = endpoint["run_id"]
        endpoint["net_motion_intervals"] = []
        for begin,end in ((0,1000),(1000,20000),(20000,50000),(50000,100000),(95000,100000),(20000,100000)):
            a,b = f"{identity}_t{begin}",f"{identity}_t{end}"
            if b+"_gamma" not in arrays or a+"_gamma" not in arrays:
                continue
            ga,gb = arrays[a+"_gamma"],arrays[b+"_gamma"]
            xa,xb = arrays[a+"_centers"],arrays[b+"_centers"]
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
    (root/"analysis").mkdir(parents=True,exist_ok=True)
    groups = list(dict.fromkeys(r["group"] for r in study.manifest()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),groups))
    records,endpoints = [],[]
    for group in groups:
        saved = json.loads((root/"analysis"/f"{group}.json").read_text())
        records.extend(saved["checkpoints"])
        endpoints.extend(saved["endpoints"])
    assert len(endpoints)==120 and len({r["run_id"] for r in endpoints})==120
    paired,selected = rankings(endpoints)
    out = root/"analysis"
    for filename,rows in (("checkpoints",records),("endpoints",endpoints),("paired_scores",paired),("selected",selected)):
        write_json(out/f"{filename}.json",rows)
    write_csv(out/"paired_scores.csv",paired)
    write_csv(out/"selected.csv",selected)
    write_csv(out/"checkpoints.csv",[{**{k:r[k] for k in IDENTITY},"step":r["step"],"failed_at":r["failed_at"],
        "executed_midpoint_mse":r.get("executed_midpoint_mse"),
        "refit_midpoint_mse":r["refits"][1]["midpoint_mse"] if not r["failed_at"] else None} for r in records])
    verification = dict(trajectories=len(endpoints),checkpoints=len(records),
        completed=sum(not r["failed_at"] for r in endpoints),failed=sum(bool(r["failed_at"]) for r in endpoints),
        refits=sum(len(r.get("refits",[])) for r in records),training_points=7473,midpoint_points=32768,
        cutoffs=CUTOFFS,primary_cutoff=1e-12,numerical_source_sha256=study.old.source_hash(),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checks=["Exact case matrix and paired initialization","Physical rate arrays and complete finite traces",
                "Imported states and histories match source artifacts exactly","Reconstructed checkpoint training MSE",
                "Frequency basis, contribution sums and residual energy closure","Both seeds required for selection"])
    write_json(out/"verification.json",verification)
    print(json.dumps(verification),flush=True)
    return records,endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--group",help="Analyze one completed group while other GPU jobs continue")
    args = parser.parse_args()
    if args.group:
        if args.group not in {r["group"] for r in study.manifest()}:
            raise ValueError("Unknown campaign group")
        analyze_group(args.root,args.group)
    else:
        collect(args.root,args.workers)


if __name__ == "__main__":
    main()
