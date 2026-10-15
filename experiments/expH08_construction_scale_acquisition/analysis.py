"""Detached evidence and artifacts only; final test data requires campaign completion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve_triangular, svd

from experiments.expH07_scale_acquisition import analysis as previous
from experiments.expH07_scale_acquisition.trajectory_diagnostics import initial_impulse
from . import data, kernel, run, study

CUTOFFS = previous.CUTOFFS
QUANTILES = previous.QUANTILES
INTERVALS = ((0,100),(100,1000),(1000,20000),(20000,50000),(50000,100000),(90000,100000))
features,coefficients,weighted_quantiles = previous.features,previous.coefficients,previous.weighted_quantiles


def ready_manifest(root):
    root = Path(root)
    rows = study.manifest()
    if json.loads((root/"manifest.json").read_text()) != rows:
        raise ValueError("Declared campaign differs from source")
    for cases in study.groups(rows):
        path = root/study.RUN/cases[0]["group"]/"endpoints.json"
        if not path.exists():
            raise ValueError("All 200 cases must finish before test evaluation")
        endpoints = json.loads(path.read_text())
        if [r["run_id"] for r in endpoints] != [r["run_id"] for r in cases]:
            raise ValueError("Endpoint case matrix differs")
        if any(r["recorded_updates"]!=data.STEPS and not r["failed_at"] for r in endpoints):
            raise ValueError("Unfinished trajectory")
    return rows


def reference_diagonal(geo):
    return np.sqrt(np.r_[geo["alpha_bias"],geo["alpha"]])


def solve_readouts(phi,y,phie,ye,diagonal):
    u,s,vh = svd(phi*diagonal/np.sqrt(len(y)),full_matrices=False,lapack_driver="gesdd")
    records,primary = [],None
    for cutoff in CUTOFFS:
        keep = s>cutoff*s[0]
        c = diagonal*(vh[keep].T@((u[:,keep].T@(y/np.sqrt(len(y))))/s[keep]))
        records.append(dict(cutoff=cutoff,rank=int(keep.sum()),coefficient_l2=float(np.linalg.norm(c)),
            train_mse=float(np.mean((phi@c-y)**2)),test_mse=float(np.mean((phie@c-ye)**2))))
        if cutoff == 1e-12:
            primary = c
    return records,primary,s


def target_and_basis(x,row,frame):
    if row["stage"] == "reproduction":
        frequencies = np.asarray(data.functions.FREQUENCIES[row["target"]])
        phases = 2*np.pi*x[:,0,None]*frequencies
        y = data.functions.target(x[:,0],row["target"],np)
    else:
        z = row["input_scale"]*x@frame[:,:row["r"]]
        phases = (z[:,:,None]*(row["kappa"]*np.array([1.,2.,4.]))).reshape(len(x),-1)
        y = data.previous.profile(z,row["kappa"]).sum(axis=1)/np.sqrt(row["r"])
    return y,np.column_stack((np.ones(len(x)),np.sin(phases),np.cos(phases)))


def checkpoint_evidence(p,x,y,xe,ye,row,geo,frame,covariance,basis_qr,age):
    phi,phie = features(x,p),features(xe,p)
    c = coefficients(p)
    residual = phie@c-ye
    activity = abs(p["c"])*phie[:,1:].std(axis=0)
    weight = activity/activity.sum() if activity.sum() else np.zeros_like(activity)
    v = np.eye(data.D)[:,:1] if row["stage"] == "reproduction" else frame[:,:row["r"]]
    alignment = p["u"]@v
    scale = abs(p["gamma"])*np.sqrt(np.maximum(np.einsum("ji,ik,jk->j",p["u"],covariance,p["u"]),0.))
    q,r = basis_qr
    projected = q.T@residual
    component_error = solve_triangular(r,projected)
    true_components = solve_triangular(r,q.T@ye)
    modes = (len(component_error)-1)//2
    relative_mode_error = np.hypot(component_error[1:1+modes],component_error[1+modes:]) / np.maximum(
        np.hypot(true_components[1:1+modes],true_components[1+modes:]),np.finfo(float).tiny)
    diagonal = reference_diagonal(geo) if row["stage"] == "reproduction" else np.ones(len(c))
    refits,refit_c,singular = solve_readouts(phi,y,phie,ye,diagonal)
    record = dict(**row,step=age,executed_train_mse=float(np.mean((phi@c-y)**2)),
        executed_test_mse=float(np.mean(residual**2)),executed_coefficient_l2=float(np.linalg.norm(c)),
        gamma_quantiles=np.quantile(abs(p["gamma"]),QUANTILES).tolist(),
        lambda_quantiles=np.quantile(abs(p["gamma"])*geo["h_ref"],QUANTILES).tolist(),
        activity_gamma_quantiles=weighted_quantiles(abs(p["gamma"]),activity),
        activity_lambda_quantiles=weighted_quantiles(abs(p["gamma"])*geo["h_ref"],activity),
        activity_scale_quantiles=weighted_quantiles(scale,activity),
        activity_subspace_mass=float(weight@(alignment**2).sum(axis=1)),
        count_subspace_mass=float(np.mean((alignment**2).sum(axis=1))),
        per_direction_activity_mass=(weight@(alignment**2)).tolist(),
        per_direction_max_alignment=np.max(abs(alignment),axis=0).tolist(),
        relative_mode_error=relative_mode_error.tolist(),basis_coefficient_errors=component_error.tolist(),
        basis_remainder_mse=float(np.mean((residual-q@projected)**2)),
        unit_norm_max_error=float(np.max(abs(np.linalg.norm(p["u"],axis=1)-1))),
        primary_metric="reference" if row["stage"] == "reproduction" else "unscaled",refits=refits)
    if age == data.STEPS and row["stage"] != "reproduction":
        record["reference_refits"],_,_ = solve_readouts(phi,y,phie,ye,reference_diagonal(geo))
    fit_error = (phie@refit_c-ye)**2
    train_projection,test_projection = x@v,xe@v
    outside = np.any((test_projection<train_projection.min(axis=0))|
                     (test_projection>train_projection.max(axis=0)),axis=1)
    record["tail"] = dict(outside_training_projection_count=int(outside.sum()),
        outside_refit_error_fraction=float(fit_error[outside].sum()/fit_error.sum()) if fit_error.sum() else 0.,
        worst_refit_error_fraction=float(fit_error.max()/fit_error.sum()) if fit_error.sum() else 0.,
        outside_executed_error_fraction=float(np.sum(residual[outside]**2)/np.sum(residual**2)) if np.any(residual) else 0.)
    arrays = dict(**p,activity=activity,alignment=alignment,scale=scale,
                  refit_c=refit_c,singular_values=singular)
    return record,arrays


def analyze_group(root,group):
    root = Path(root)
    rows = [r for r in ready_manifest(root) if r["group"] == group]
    folder = root/study.RUN/group
    output = root/"analysis"/group
    output.parent.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((folder/"configuration.json").read_text())
    assert cfg["source_sha256"] == run.source_hashes() and cfg["cases"] == rows
    input_names = ["latest.pkl","trace.npz","data.npz","initial.npz","reference.npz","rates.npz",
                   "configuration.json","endpoints.json"]
    input_names += [path.name for path in sorted(folder.glob("step_*.pkl"))]
    provenance = dict(analysis_sha256=run.sha(__file__),previous_analysis_sha256=run.sha(previous.__file__),
        **{name:run.sha(folder/name) for name in input_names})
    if output.with_suffix(".json").exists() and output.with_suffix(".npz").exists():
        if json.loads(output.with_suffix(".json").read_text())["provenance"] == provenance:
            return group
    saved = run.read(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as archive:
        trace = archive["values"]
        assert tuple(archive["columns"]) == kernel.TRACE
    np.testing.assert_array_equal(trace,np.concatenate(saved["histories"]))
    failed = np.asarray(saved["state"]["failed_at"])
    endpoints = run.endpoints(rows,trace,saved["validation"],failed)
    assert endpoints == json.loads((folder/"endpoints.json").read_text())
    for i,failure in enumerate(failed):
        assert np.isfinite(trace[:failure-1 if failure else len(trace),i]).all()
        if failure:
            assert np.isnan(trace[failure-1:,i]).all()
    with np.load(folder/"data.npz") as archive:
        x,y,xv,yv,frame = [archive[k] for k in ("train_x","train_y","validation_x","validation_y","target_frame")]
    with np.load(folder/"reference.npz") as archive:
        geo = dict(archive)
    with np.load(folder/"rates.npz") as archive:
        rates = {k:archive[k] for k in kernel.GROUPS}
    first = rows[0]
    np.testing.assert_allclose(target_and_basis(x,first,frame)[0],y,rtol=0,atol=1e-13)
    np.testing.assert_allclose(target_and_basis(xv,first,frame)[0],yv,rtol=0,atol=1e-13)
    xe,_ = data.samples(first,"test")
    ye,basis = target_and_basis(xe,first,frame)
    basis_qr = np.linalg.qr(basis,mode="reduced")
    covariance = np.cov(x,rowvar=False,bias=True)
    expected_ages = [age for age in data.SNAPSHOT_AGES if age<=len(trace)]
    if any(not (folder/f"step_{age:06d}.pkl").exists() for age in expected_ages):
        raise ValueError("Incomplete downloaded snapshot history")
    states = {age:run.read(folder/f"step_{age:06d}.pkl") for age in expected_ages}
    for age,state in states.items():
        assert np.all(state["step"]==age)
    with np.load(folder/"initial.npz") as archive:
        for k in kernel.GROUPS:
            np.testing.assert_array_equal(states[0]["params"][k],np.stack([archive[k]]*len(rows)))
    records,arrays = [],{k:geo[k] for k in ("h_ref","alpha","bundle_id","core","h_grid")}
    for age in data.REFIT_AGES:
        if age not in states:
            continue
        state = states[age]
        for i,row in enumerate(rows):
            if failed[i] and age>=failed[i]:
                continue
            p = {k:v[i] for k,v in state["params"].items()}
            if row["setting"] == "frozen":
                np.testing.assert_array_equal(p["gamma"],states[0]["params"]["gamma"][i])
                np.testing.assert_array_equal(state["m"]["gamma"][i],0.)
            if row["direction"] == "oracle":
                np.testing.assert_array_equal(p["u"],states[0]["params"]["u"][i])
            record,values = checkpoint_evidence(p,x,y,xe,ye,row,geo,frame,covariance,basis_qr,age)
            assert record["unit_norm_max_error"]<1e-13
            np.testing.assert_allclose(record["executed_train_mse"],state["mse"][i],rtol=1e-8,atol=1e-15)
            records.append(record)
            arrays.update({row["run_id"]+f"_t{age}_"+k:v for k,v in values.items()})
    for i,row in enumerate(rows):
        prefix = row["run_id"]+"_"
        valid_ages = [age for age in states if not failed[i] or age<failed[i]]
        gamma = np.stack([states[t]["params"]["gamma"][i] for t in valid_ages])
        impulse = initial_impulse(gamma[0],states[0]["gradient"]["gamma"][i],rates["gamma"][i],valid_ages)
        if 1 in valid_ages:
            np.testing.assert_allclose(impulse[valid_ages.index(1)],gamma[valid_ages.index(1)],rtol=1e-13,atol=1e-14)
        arrays[prefix+"state_ages"] = np.array(valid_ages)
        arrays[prefix+"gamma_history"] = gamma
        arrays[prefix+"impulse_history"] = impulse
        val_ages = np.array([v["step"] for v in saved["validation"]])
        arrays[prefix+"validation_ages"] = val_ages
        arrays[prefix+"validation"] = np.array([v["mse"][i] if v["mse"][i] is not None else np.nan for v in saved["validation"]])
        positions = np.unique(np.r_[np.array(data.EARLY[1:])-1,np.arange(199,len(trace),200),len(trace)-1])
        positions = positions[positions<len(trace)]
        arrays[prefix+"trace_ages"] = positions+1
        arrays[prefix+"trace"] = trace[positions,i]
        window_ages = np.arange(2000,len(trace)+1,200)
        arrays[prefix+"window_ages"] = window_ages
        arrays[prefix+"window"] = np.array([trace[t-2000:t,i,0].mean() for t in window_ages])
        endpoint = endpoints[i]
        endpoint["motion"] = []
        terminal_activity = arrays.get(prefix+f"t{data.STEPS}_activity")
        weights = (terminal_activity/terminal_activity.sum() if terminal_activity is not None
                   and terminal_activity.sum() else None)
        for start,end in INTERVALS:
            if start not in valid_ages or end not in valid_ages:
                continue
            a,b = [{k:v[i] for k,v in states[t]["params"].items()} for t in (start,end)]
            motion = previous.motion(a,b,trace[:,i],start,end)
            motion.update(lambda_net_rms=float(np.sqrt(np.mean((geo["h_ref"]*(b["gamma"]-a["gamma"]))**2))),
                lambda_path=float(trace[start:end,i,-3].sum()),
                center_over_h_path=float(trace[start:end,i,-2].sum()))
            if weights is not None:
                angular=2*np.arcsin(np.minimum(np.linalg.norm(b["u"]-a["u"],axis=1)/2,1.))
                for name,delta in dict(abs_slope=abs(b["gamma"])-abs(a["gamma"]),
                    abs_lambda=geo["h_ref"]*(abs(b["gamma"])-abs(a["gamma"])),
                    direction_angle=angular,center_over_h=(b["centers"]-a["centers"])/geo["h_ref"]).items():
                    motion["fixed_activity_"+name+"_net_rms"]=float(np.sqrt(weights@(delta*delta)))
            endpoint["motion"].append(motion)
        endpoint["windows"] = [dict(start=start,end=end,train_mean=float(trace[start:end,i,0].mean()),
            validation_mean=float(np.mean(arrays[prefix+"validation"][(val_ages>start)&(val_ages<=end)])),
            trace_means={name:float(trace[start:end,i,j].mean()) for j,name in enumerate(kernel.TRACE)})
            for start,end in ((10000,20000),(40000,50000),(80000,90000),(90000,100000))
            if end<=len(trace) and (not failed[i] or end<failed[i])]
        if not failed[i] and len(trace)==data.STEPS:
            errors = []
            for age in data.LATE_AGES:
                p = {k:v[i] for k,v in states[age]["params"].items()}
                error = (features(xe,p)@coefficients(p)-ye)**2
                errors.append(error.reshape(8,-1).mean(axis=1))
            endpoint.update(test_late_mean=float(np.mean(errors)),
                test_late_values=np.mean(errors,axis=1).tolist(),test_late_block_means=np.mean(errors,axis=0).tolist())
            activity = arrays[prefix+f"t{data.STEPS}_activity"]
            arrays[prefix+"terminal_activity"] = activity
            endpoint["impulse"] = [dict(step=t,actual_quantiles=weighted_quantiles(abs(gamma[j]),activity),
                predicted_quantiles=weighted_quantiles(abs(impulse[j]),activity),
                difference_rms=float(np.sqrt(np.mean((gamma[j]-impulse[j])**2)))) for j,t in enumerate(valid_ages)
                if t in (1,10,100,1000,20000,50000,100000)]
        else:
            endpoint.update(test_late_mean=None,test_late_values=[],test_late_block_means=[])
    for name in input_names:
        assert run.sha(folder/name) == provenance[name]
    audit = dict(train_input_sha256=run.array_sha(x),validation_input_sha256=run.array_sha(xv),
        test_input_sha256=run.array_sha(xe),target_frame_sha256=run.array_sha(frame),
        source_sha256=cfg["source_sha256"],checkpoint_dictionaries=len(records),
        test_role="Final evaluation after declared campaign completion; reproduction uses midpoint sampling")
    np.savez_compressed(output.with_suffix(".npz"),**arrays)
    run.io.write_json(output.with_suffix(".json"),dict(provenance=provenance,audit=audit,
        checkpoints=records,endpoints=endpoints))
    print(json.dumps(dict(group=group,checkpoints=len(records),finite_complete=int(np.sum(failed==0)))),flush=True)
    return group


def benchmark_refits(root):
    root = Path(root)
    records = []
    for rows in study.groups(study.benchmark_rows()):
        row = rows[-1]; folder = root/study.RUN/row["group"]
        saved = run.read(folder/"step_001000.pkl")
        p = {k:v[-1] for k,v in saved["params"].items()}
        with np.load(folder/"data.npz") as arrays:
            x,y,xv,yv = [arrays[k] for k in ("train_x","train_y","validation_x","validation_y")]
        begin = time.perf_counter()
        phi,phiv = features(x,p),features(xv,p)
        feature_seconds = time.perf_counter()-begin
        begin = time.perf_counter()
        fits,_,_ = solve_readouts(phi,y,phiv,yv,np.ones(row["width"]+1))
        records.append(dict(group=row["group"],feature_seconds=feature_seconds,
            refit_seconds=time.perf_counter()-begin,validation_refit_mse=fits[1]["test_mse"],
            rank=fits[1]["rank"],test_used=False))
    run.io.write_json(root/"refit_benchmark.json",records)
    print(json.dumps(records),flush=True)


def collect(root,workers=2):
    root = Path(root)
    rows = ready_manifest(root)
    names = [g[0]["group"] for g in study.groups(rows)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),names))
    records,endpoints,audits = [],[],{}
    for name in names:
        saved = json.loads((root/"analysis"/(name+".json")).read_text())
        records.extend(saved["checkpoints"]); endpoints.extend(saved["endpoints"]); audits[name]=saved["audit"]
    paired = {}
    split_hashes = {}
    for cases in study.groups(rows):
        row = cases[0]; folder = root/study.RUN/row["group"]
        with np.load(folder/"initial.npz") as archive:
            p = dict(archive)
        with np.load(folder/"reference.npz") as archive:
            geo = dict(archive)
        with np.load(folder/"rates.npz") as archive:
            for i,case in enumerate(cases):
                for k,v in data.rates(case,geo).items():
                    np.testing.assert_array_equal(archive[k][i],v)
        key = (row["stage"]=="reproduction",row["width"],row["mesh"],row["seed"])
        reference = paired.setdefault(key,p)
        for k in ("c","gamma","centers","b"):
            np.testing.assert_array_equal(p[k],reference[k])
        if row["stage"] != "reproduction":
            hashes = tuple(audits[row["group"]][k] for k in
                           ("train_input_sha256","validation_input_sha256","test_input_sha256"))
            assert hashes == split_hashes.setdefault(row["seed"],hashes)
            assert len(set(hashes)) == 3
            if row["direction"] == "learned":
                expected,_ = data.initial(row)
                np.testing.assert_array_equal(p["u"],expected["u"])
            else:
                with np.load(folder/"data.npz") as archive:
                    expected_u = archive["target_frame"][:,geo["bundle_id"]%row["r"]].T
                np.testing.assert_array_equal(p["u"],expected_u)
    for entry in json.loads((root/"benchmark_retention.json").read_text()):
        folder = root/study.RUN/entry["group"]
        for name,key in (("step_001000.pkl","step_state_sha256"),("initial.npz","initial_sha256"),
                         ("reference.npz","reference_sha256"),("rates.npz","rates_sha256")):
            assert run.sha(folder/name)==entry[key]
        with np.load(folder/"trace.npz") as archive:
            assert run.array_sha(archive["values"][:1000])==entry["trace_prefix_sha256"]
    summary = dict(trajectories=len(endpoints),finite_complete=sum(not r["failed_at"] and r["recorded_updates"]==data.STEPS for r in endpoints),
        checkpoint_dictionaries=len(records),benchmark_prefixes_verified=True,training_state_unchanged=True,
        paired_initializations_verified=True,rate_vectors_verified=True,split_hashes_verified=True,audits=audits)
    for name,value in (("checkpoints",records),("endpoints",endpoints),("verification",summary)):
        run.io.write_json(root/"analysis"/(name+".json"),value)
    flat = [{k:r[k] for k in (*rows[0],"recorded_updates","failed_at","train_window_mse","validation_late_mean","test_late_mean")} for r in endpoints]
    run.io.write_csv(root/"analysis"/"endpoints.csv",flat)
    print(json.dumps({k:v for k,v in summary.items() if k!="audits"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--benchmark",action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark_refits(args.root)
    else:
        collect(args.root,args.workers)
