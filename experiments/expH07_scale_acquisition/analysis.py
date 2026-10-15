"""Detached geometry evidence; test evaluation requires the completed campaign."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve_triangular, svd

from . import data, kernel, run, study

CUTOFFS = (1e-10, 1e-12, 1e-14)
QUANTILES = (0., .1, .25, .5, .75, .9, 1.)
INTERVALS = ((0,100), (100,1000), (1000,20000), (20000,50000), (50000,100000))


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def features(x, p):
    return np.column_stack((np.ones(len(x)), np.tanh((x @ p["u"].T-p["centers"])*p["gamma"])))


def coefficients(p):
    return np.r_[p["b"],p["c"]]


def refit(decomposition, y, cutoff):
    u,s,vh = decomposition
    keep = s > cutoff*s[0]
    return vh[keep].T @ ((u[:,keep].T @ (y/np.sqrt(len(y)))) / s[keep]), int(keep.sum())


def weighted_quantiles(values, weights):
    if weights.sum() == 0:
        return [None]*len(QUANTILES)
    order = np.argsort(values)
    return np.interp(QUANTILES,np.cumsum(weights[order])/weights.sum(),values[order]).tolist()


def target_basis(x, v, kappa):
    phases = (x @ v)[:,:,None]*(kappa*np.array([1.,2.,4.]))
    return np.column_stack((np.ones(len(x)),np.sin(phases).reshape(len(x),-1),np.cos(phases).reshape(len(x),-1)))


def checkpoint_evidence(p, x, y, xe, ye, v, covariance, basis_qr):
    phi,phie = features(x,p),features(xe,p)
    c = coefficients(p)
    executed = phie @ c
    residual = executed-ye
    activity = abs(p["c"])*phie[:,1:].std(axis=0)
    weight = activity/activity.sum() if activity.sum() else np.zeros_like(activity)
    scale = abs(p["gamma"])*np.sqrt(np.maximum(np.einsum("ji,ik,jk->j",p["u"],covariance,p["u"]),0.))
    alignment = p["u"] @ v
    mass = alignment**2
    q,r = basis_qr
    projected = q.T @ residual
    component_errors = solve_triangular(r,projected)
    remainder = residual-q@projected
    record = dict(executed_test_mse=float(np.mean(residual**2)),
        executed_train_mse=float(np.mean((phi@c-y)**2)),
        executed_coefficient_l2=float(np.linalg.norm(c)),
        scale_quantiles=np.quantile(scale,QUANTILES).tolist(),
        activity_scale_quantiles=weighted_quantiles(scale,activity),
        gamma_signed_quantiles=np.quantile(p["gamma"],QUANTILES).tolist(),
        activity_subspace_mass=float(weight @ mass.sum(axis=1)),
        count_subspace_mass=float(np.mean(mass.sum(axis=1))),
        per_direction_activity_mass=(weight @ mass).tolist(),
        per_direction_max_alignment=np.max(abs(alignment),axis=0).tolist(),
        basis_coefficient_errors=component_errors.tolist(),
        basis_projected_error_mse=float(np.sum(projected**2)/len(ye)),
        basis_remainder_mse=float(np.mean(remainder**2)),
        unit_norm_max_error=float(np.max(abs(np.linalg.norm(p["u"],axis=1)-1))),refits=[])
    decomposition = svd(phi/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd")
    arrays = {**p,"scale":scale,"activity":activity,"alignment":alignment,
              "singular_values":decomposition[1]}
    for cutoff in CUTOFFS:
        fitted,rank = refit(decomposition,y,cutoff)
        residual_fit = phie@fitted-ye
        item = dict(cutoff=cutoff,rank=rank,coefficient_l2=float(np.linalg.norm(fitted)),
                    train_mse=float(np.mean((phi@fitted-y)**2)),test_mse=float(np.mean(residual_fit**2)))
        record["refits"].append(item)
        if cutoff == 1e-12:
            arrays["refit_c"] = fitted
    return record,arrays


def ready_manifest(root):
    """No test evaluation until every declared run has returned an endpoint."""
    root = Path(root)
    selection = json.loads((root/"selection.json").read_text())
    discovery = json.loads((root/"discovery.json").read_text())
    discovery_endpoints = [r for g in discovery for r in g["endpoints"]]
    if study.select(discovery_endpoints) != selection:
        raise ValueError("Selection no longer matches discovery evidence")
    transfer = json.loads((root/"transfer.json").read_text())
    expected = study.manifest()+study.manifest("transfer",selection)
    actual = discovery_endpoints+[r for g in transfer for r in g["endpoints"]]
    if len(actual) != len(expected) or {r["run_id"] for r in actual} != {r["run_id"] for r in expected}:
        raise ValueError("All declared trajectories must finish before opening test data")
    if any(r["recorded_updates"] != data.STEPS and not r["failed_at"] for r in actual):
        raise ValueError("Unfinished training trajectory")
    return expected


def motion(a,b,trace,start,end):
    rms = lambda x:float(np.sqrt(np.mean(x*x)))
    angular = 2*np.arcsin(np.minimum(np.linalg.norm(b["u"]-a["u"],axis=1)/2,1.))
    result = dict(start=start,end=end,slope_net_rms=rms(b["gamma"]-a["gamma"]),
                  abs_slope_net_rms=rms(abs(b["gamma"])-abs(a["gamma"])),
                  center_net_rms=rms(b["centers"]-a["centers"]),direction_net_angle_rms=rms(angular),
                  readout_net_rms=rms(b["c"]-a["c"]),
                  weight_net_rms=rms(b["gamma"][:,None]*b["u"]-a["gamma"][:,None]*a["u"]))
    for name,index in (("slope",1),("center",2),("direction_angle",3),("readout",4),("weight",5),("abs_slope",6)):
        result[name+"_path"] = float(trace[start:end,index].sum())
    assert result["slope_net_rms"] <= result["slope_path"]+1e-11
    assert result["center_net_rms"] <= result["center_path"]+1e-11
    return result


def analyze_group(root, group):
    root = Path(root)
    rows = [r for r in ready_manifest(root) if r["group"] == group]
    folder = root/study.RUN/group
    output = root/"analysis"/group
    output.parent.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((folder/"configuration.json").read_text())
    assert cfg["source_sha256"] == run.source_hashes() and cfg["cases"] == rows
    provenance = dict(analysis_sha256=run.sha(__file__),latest_sha256=run.sha(folder/"latest.pkl"),
                      trace_sha256=run.sha(folder/"trace.npz"),selection_sha256=run.sha(root/"selection.json"),
                      data_sha256=run.sha(folder/"data.npz"),initial_sha256=run.sha(folder/"initial.npz"))
    if output.with_suffix(".json").exists() and output.with_suffix(".npz").exists():
        if json.loads(output.with_suffix(".json").read_text())["provenance"] == provenance:
            return group
    saved = run.read(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as archive:
        trace = archive["values"]
        assert tuple(archive["columns"]) == kernel.TRACE
    np.testing.assert_array_equal(trace,np.concatenate(saved["histories"]))
    assert np.all(saved["state"]["step"] == len(trace))
    failed = np.asarray(saved["state"]["failed_at"])
    endpoints = run.endpoints(rows,trace,saved["validation"],failed)
    assert endpoints == json.loads((folder/"endpoints.json").read_text())
    for index,failure in enumerate(failed):
        assert np.isfinite(trace[:failure-1 if failure else len(trace),index]).all()
        if failure:
            assert np.isnan(trace[failure-1:,index]).all()
    with np.load(folder/"data.npz") as archive:
        x,y,xv,yv = [archive[k] for k in ("train_x","train_y","validation_x","validation_y")]
    first = rows[0]
    oracle_folder = root/study.RUN/group.replace("_learned_","_oracle_")
    with np.load(oracle_folder/"initial.npz") as archive:
        v = archive["u"][:first["r"]].T
    # Use the actual training-frame bytes, avoiding platform QR differences.
    target = lambda xx:data.profile(xx@v,first["kappa"]).sum(axis=1)/np.sqrt(first["r"])
    target_difference = float(max(np.max(abs(target(x)-y)),np.max(abs(target(xv)-yv))))
    np.testing.assert_allclose(target(x),y,rtol=0,atol=1e-13)
    np.testing.assert_allclose(target(xv),yv,rtol=0,atol=1e-13)
    xe = data.inputs(first["seed"],"test")
    ye = target(xe)
    assert not np.array_equal(x[:100],xe[:100]) and not np.array_equal(xv[:100],xe[:100])
    covariance = np.cov(x,rowvar=False,bias=True)
    basis_qr = np.linalg.qr(target_basis(xe,v,first["kappa"]),mode="reduced")
    states = {0:run.read(folder/"step_000000.pkl")}
    with np.load(folder/"initial.npz") as archive:
        for key in kernel.GROUPS:
            np.testing.assert_array_equal(states[0]["params"][key],np.stack([archive[key]]*len(rows)))
    records,arrays = [],{}
    ages = [age for age in data.REFIT_AGES if age <= len(trace)]
    for age in ages:
        state = states.setdefault(age,run.read(folder/f"step_{age:06d}.pkl"))
        assert np.all(state["step"] == age)
        for index,row in enumerate(rows):
            if failed[index] and age >= failed[index]:
                continue
            p = {key:value[index] for key,value in state["params"].items()}
            if row["rate_gamma"] == 0:
                np.testing.assert_array_equal(p["gamma"],states[0]["params"]["gamma"][index])
                np.testing.assert_array_equal(state["m"]["gamma"][index],0.)
                np.testing.assert_array_equal(state["v"]["gamma"][index],0.)
            if row["direction"] == "oracle":
                np.testing.assert_array_equal(p["u"],states[0]["params"]["u"][index])
                np.testing.assert_array_equal(state["m"]["u"][index],0.)
            record,values = checkpoint_evidence(p,x,y,xe,ye,v,covariance,basis_qr)
            assert record["unit_norm_max_error"] < 1e-13
            np.testing.assert_allclose(record["executed_train_mse"],state["mse"][index],rtol=1e-8,atol=1e-15)
            record.update(**row,step=age)
            records.append(record)
            prefix = row["run_id"]+f"_t{age}_"
            arrays.update({prefix+key:value for key,value in values.items()})
    for index,row in enumerate(rows):
        endpoint = endpoints[index]
        endpoint["motion_intervals"] = []
        for start,end in INTERVALS:
            if end > len(trace) or (failed[index] and end >= failed[index]):
                continue
            pa,pb = [{k:v[index] for k,v in states[t]["params"].items()} for t in (start,end)]
            endpoint["motion_intervals"].append(motion(pa,pb,trace[:,index],start,end))
        late_errors,blocks = [],[]
        if not failed[index] and len(trace) == data.STEPS:
            for age in data.LATE_AGES:
                state = states.setdefault(age,run.read(folder/f"step_{age:06d}.pkl"))
                p = {k:v[index] for k,v in state["params"].items()}
                error = (features(xe,p)@coefficients(p)-ye)**2
                late_errors.append(float(error.mean()))
                blocks.append(error.reshape(8,8192).mean(axis=1))
            endpoint.update(test_late_mean=float(np.mean(late_errors)),test_late_values=late_errors,
                            test_late_block_means=np.mean(blocks,axis=0).tolist())
        else:
            endpoint.update(test_late_mean=None,test_late_values=[],test_late_block_means=[])
        positions = np.unique(np.r_[np.arange(0,len(trace),200),len(trace)-1])
        arrays[row["run_id"]+"_trace_ages"] = positions+1
        arrays[row["run_id"]+"_trace"] = trace[positions,index]
        # Use cumulative paths for interval inspection, not sparse-step sums.
        arrays[row["run_id"]+"_cumulative_paths"] = np.cumsum(trace[:,index,1:7],axis=0)[positions]
        loss = trace[:,index,0]
        window = np.convolve(loss,np.ones(2000)/2000,mode="valid") if len(loss) >= 2000 else np.array([])
        arrays[row["run_id"]+"_window_ages"] = np.arange(2000,len(loss)+1,200)
        arrays[row["run_id"]+"_window"] = window[::200]
    # Training-state files must remain unchanged by all detached operations.
    assert run.sha(folder/"latest.pkl") == provenance["latest_sha256"]
    assert run.sha(folder/"trace.npz") == provenance["trace_sha256"]
    audit = dict(target_reconstruction_max_abs_difference=target_difference,
                 train_input_sha256=array_sha(x),validation_input_sha256=array_sha(xv),test_input_sha256=array_sha(xe),
                 target_frame_sha256=array_sha(v),checkpoint_dictionaries=len(records),
                 source_sha256=cfg["source_sha256"],test_role="final evaluation after campaign completion")
    run.io.write_json(output.with_suffix(".json"),dict(provenance=provenance,audit=audit,
                                                     checkpoints=records,endpoints=endpoints))
    np.savez_compressed(output.with_suffix(".npz"),**arrays)
    print(json.dumps(dict(group=group,checkpoints=len(records),complete=sum(not f for f in failed))),flush=True)
    return group


def benchmark_refit(root):
    """Timing only on an existing training/validation state; never reads test data."""
    root = Path(root)
    folder = root/study.RUN/"discovery_r2_k1_s0_learned_c1e-03"
    state = run.read(folder/"step_005000.pkl")
    p = {k:v[3] for k,v in state["params"].items()}
    with np.load(folder/"data.npz") as archive:
        x,y,xv,yv = [archive[k] for k in ("train_x","train_y","validation_x","validation_y")]
    start = time.perf_counter();phi = features(x,p);feature_seconds = time.perf_counter()-start
    start = time.perf_counter();decomposition = svd(phi/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd");svd_seconds = time.perf_counter()-start
    start = time.perf_counter();fitted,rank = refit(decomposition,y,1e-12);error = np.mean((features(xv,p)@fitted-yv)**2);eval_seconds = time.perf_counter()-start
    result = dict(feature_seconds=feature_seconds,svd_seconds=svd_seconds,refit_validation_seconds=eval_seconds,
                  rank=rank,validation_refit_mse=float(error),test_used=False)
    run.io.write_json(root/"refit_benchmark.json",result)
    print(json.dumps(result),flush=True)


def collect(root,workers=2):
    root = Path(root)
    rows = ready_manifest(root)
    names = list(dict.fromkeys(r["group"] for r in rows))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),names))
    records,endpoints,audits = [],[],{}
    for name in names:
        saved = json.loads((root/"analysis"/(name+".json")).read_text())
        records.extend(saved["checkpoints"]);endpoints.extend(saved["endpoints"]);audits[name]=saved["audit"]
    for seed in data.SEEDS:
        seed_rows = [r[0] for r in study.groups(rows) if r[0]["seed"] == seed]
        selected_audits = [audits[r["group"]] for r in seed_rows]
        for key in ("train_input_sha256","validation_input_sha256","test_input_sha256"):
            assert len({a[key] for a in selected_audits}) == 1
        initials = []
        for row in seed_rows:
            with np.load(root/study.RUN/row["group"]/"initial.npz") as archive:
                initials.append({key:archive[key] for key in kernel.GROUPS})
        learned_u = next(p["u"] for row,p in zip(seed_rows,initials) if row["direction"] == "learned")
        max_r = max(row["r"] for row in seed_rows)
        full_frame = next(p["u"][:max_r].T for row,p in zip(seed_rows,initials)
                          if row["direction"] == "oracle" and row["r"] == max_r)
        for row,p in zip(seed_rows,initials):
            for key in ("c","gamma","centers","b"):
                np.testing.assert_array_equal(p[key],initials[0][key])
            expected_u = learned_u if row["direction"] == "learned" else full_frame[:,np.arange(data.WIDTH)%row["r"]].T
            np.testing.assert_array_equal(p["u"],expected_u)
    retained = json.loads((root/"benchmark_retention.json").read_text())
    for record in retained:
        folder = root/study.RUN/record["group"]
        assert run.sha(folder/"step_005000.pkl") == record["step_state_sha256"]
        assert run.sha(folder/"initial.npz") == record["initial_sha256"]
        with np.load(folder/"trace.npz") as archive:
            assert array_sha(archive["values"][:5000]) == record["trace_prefix_sha256"]
    summary = dict(trajectories=len(endpoints),finite_complete=sum(not r["failed_at"] and r["recorded_updates"] == data.STEPS for r in endpoints),
                   retained_case_updates=sum(r["recorded_updates"] for r in endpoints),
                   checkpoint_dictionaries=len(records),refit_evaluations=len(records)*len(CUTOFFS),
                   benchmark_prefixes_verified=True,split_hashes_verified=True,
                   paired_initial_arrays_verified=True,audits=audits)
    for name,value in (("checkpoints",records),("endpoints",endpoints),("verification",summary)):
        run.io.write_json(root/"analysis"/(name+".json"),value)
    flat = [{k:r[k] for k in (*study.manifest()[0].keys(),"recorded_updates","failed_at","train_window_mse",
                             "validation_late_mean","test_late_mean")} for r in endpoints]
    run.io.write_csv(root/"analysis"/"endpoints.csv",flat)
    print(json.dumps({k:v for k,v in summary.items() if k != "audits"}),flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--group")
    parser.add_argument("--benchmark",action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark_refit(args.root)
    elif args.group:
        analyze_group(args.root,args.group)
    else:
        collect(args.root,args.workers)
