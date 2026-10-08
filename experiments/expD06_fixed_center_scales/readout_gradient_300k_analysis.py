"""Audit the continuation boundary and compare executed and detached trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np

from . import readout_gradient_300k as study, readout_gradient_100k_analysis as previous
from . import cosine_readout_100k_analysis as evidence
from .phase_space_100k_analysis import window_curve, mode_basis

AGES=(100000,150000,200000,250000,300000)
INTERVALS=((100000,150000),(150000,200000),(200000,250000),(250000,300000),
           (100000,300000),(290000,300000))


def scores(row,trace,failed):
    if failed:
        assert np.isfinite(trace[:failed-1]).all() and np.isnan(trace[failed-1:]).all()
    else:
        assert np.isfinite(trace).all()
    curve=window_curve(trace[:,0])
    result={**row,"failed_at":failed,"recorded_updates":len(trace)}
    for age in AGES:
        result[f"window_{age//1000}k"]=float(curve[age-2000]) if age<=len(trace) and (not failed or age<failed) else None
    result["first_2k_window_below"]={}
    for level in (1e-4,1e-6,1e-8,1e-10):
        hits=np.flatnonzero(np.isfinite(curve)&(curve<=level))
        result["first_2k_window_below"][str(level)]=int(hits[0]+2000) if len(hits) else None
    return result,curve


def terminal_sampling(record,arrays,case,g,grids,targets):
    """Repeat the same decomposition only to evaluate all terminal refits on the fine grid."""
    stem=f"{case['run_id']}_t{study.STEPS}"
    c,gamma,centers=[arrays[stem+"_"+k] for k in ("c","gamma","centers")]
    phi=evidence.diagnostics.features(grids[0],centers,gamma)
    phif=evidence.diagnostics.features(grids[2],centers,gamma)
    decomposition=evidence.svd(phi*g.d/np.sqrt(len(grids[0])),full_matrices=False,lapack_driver="gesdd")
    for fit in record["refits"]:
        coefficients,rank=evidence.refit_coefficients(g,decomposition,targets[0],fit["cutoff"])
        assert rank==fit["rank"]
        np.testing.assert_allclose(np.linalg.norm(coefficients),fit["coefficient_l2"],rtol=1e-12)
        if fit["cutoff"]==1e-12:
            np.testing.assert_allclose(coefficients,arrays[stem+"_refit_c"],rtol=1e-12,atol=1e-12)
        fit["fine_midpoint_mse"]=float(np.mean((evidence.block_prediction(phif,coefficients)-targets[2])**2))
        fit["fine_over_coarse"]=fit["fine_midpoint_mse"]/fit["midpoint_mse"]
    record["executed_fine_midpoint_mse"]=float(np.mean((phif@c-targets[2])**2))
    record["executed_fine_over_coarse"]=record["executed_fine_midpoint_mse"]/record["executed_midpoint_mse"]


def analyze_group(root,group):
    root=Path(root);prior=study.prior
    oldroot=root.parent/prior.ROOT.name
    row=next(r for r in study.manifest() if r["group"]==group)
    folder=root/study.RUN/group;output=root/"analysis"/group
    output.parent.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((folder/"configuration.json").read_text())
    assert cfg["cases"]==[row] and cfg["samples"]==7473
    for key,path in (("runner_sha256",study.__file__),("prior_runner_sha256",prior.__file__),
                     ("kernel_sha256",prior.kernel.__file__),("target_source_sha256",prior.data.__file__)):
        assert cfg[key]==prior.sha(path)
    assert cfg["historical_source_sha256"]==prior.io.source_hash()
    oldpath=oldroot/"analysis"/group
    provenance=dict(analysis_sha256=prior.sha(__file__),refit_implementation_sha256=prior.sha(evidence.__file__),
        latest_sha256=prior.sha(folder/"latest.pkl"),trace_sha256=prior.sha(folder/"trace.npz"),
        prior_analysis_json_sha256=prior.sha(oldpath.with_suffix(".json")))
    if output.with_suffix(".json").exists() and output.with_suffix(".npz").exists():
        if json.loads(output.with_suffix(".json").read_text())["provenance"]==provenance:return group
    source,histories,_,lineage=study.origin_state(row,oldroot/prior.RUN)
    assert lineage==json.loads((folder/"lineage.json").read_text())
    study.same_tree(source,prior.read_pickle(folder/"step_100000.pkl"))
    saved=prior.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as archive:
        trace=archive["values"]
        assert tuple(archive["columns"])==prior.kernel.TRACE
    np.testing.assert_array_equal(trace,np.concatenate(saved["histories"]))
    np.testing.assert_array_equal(trace[:study.START],np.concatenate(histories))
    assert trace.shape[1:]==(1,len(prior.kernel.TRACE)) and int(saved["state"]["step"][0])==len(trace)
    failed=int(saved["state"]["failed_at"][0])
    endpoint,curve=scores(row,trace[:,0],failed)
    cached=json.loads(oldpath.with_suffix(".json").read_text())
    assert cached["provenance"]["analysis_sha256"]==prior.sha(previous.__file__)
    assert cached["provenance"]["refit_implementation_sha256"]==prior.sha(evidence.__file__)
    assert cached["provenance"]["latest_sha256"]==lineage["source_latest_sha256"]
    assert cached["provenance"]["trace_sha256"]==lineage["source_trace_sha256"]
    records=[r for r in cached["checkpoints"] if r["run_id"]==row["run_id"]]
    boundary=next(r for r in records if r["step"]==study.START)
    records=[{**r,"evidence_origin":"verified_100k_campaign"} for r in records if r["step"]<study.START]
    with np.load(oldpath.with_suffix(".npz")) as archive:
        arrays={k:archive[k] for k in archive.files if k.startswith(row["run_id"]+"_t") and "_trace_" not in k}
    rid=row["run_id"]
    arrays[rid+"_window"]=curve
    positions=np.unique(np.r_[np.arange(0,len(trace),200),len(trace)-1])
    arrays[rid+"_trace_ages"]=positions+1;arrays[rid+"_trace_sample"]=trace[positions,0]
    g,_,_,_=prior.data.setup(row["target"],row["seed"])
    grids=(np.linspace(-1,1,7473),evidence.diagnostics.midpoint_grid(32768),evidence.diagnostics.midpoint_grid(65536))
    targets=tuple(prior.data.target(x,row["target"],np) for x in grids)
    modes=mode_basis(grids[1],prior.data.FREQUENCIES[row["target"]]);target_modes=modes@targets[1]/len(grids[1])
    for age in study.REFIT_STEPS:
        if age>len(trace) or (failed and age>=failed):continue
        state=prior.read_pickle(folder/f"step_{age:06d}.pkl")
        assert int(state["step"][0])==age
        np.testing.assert_array_equal(state["initial_gain"],source["initial_gain"])
        np.testing.assert_allclose(state["gradient"]["gamma"],state["params"]["c"][:,1:]*state["slope_signal"],rtol=1e-7,atol=1e-16)
        np.testing.assert_allclose(state["mse"][0],trace[age-1,0,0],rtol=0,atol=0)
        record,values=evidence.checkpoint_evidence(row,state,age,trace[:,0],g,grids,targets,modes,target_modes)
        record.update(rule=row["rule"],rate_cell=row["rate_cell"],stage="continuation",
            executed_coefficient_l2=float(np.linalg.norm(state["params"]["c"][0])),
            negative_slope_fraction=float(np.mean(state["params"]["gamma"]<0)),
            last_update_diagnostics=dict(zip(prior.kernel.TRACE[4:],map(float,trace[age-1,0,4:]))))
        if age==study.START:
            for key in ("executed_midpoint_mse","executed_train_mse","window_train_mse"):
                np.testing.assert_allclose(record[key],boundary[key],rtol=1e-12,atol=1e-20)
            for a,b in zip(record["refits"],boundary["refits"]):
                assert a["rank"]==b["rank"]
                np.testing.assert_allclose([a["midpoint_mse"],a["coefficient_l2"]],
                                           [b["midpoint_mse"],b["coefficient_l2"]],rtol=1e-12,atol=1e-20)
        if age==study.STEPS:terminal_sampling(record,values,row,g,grids,targets)
        records.append(record);arrays.update(values)
    endpoint["motion_intervals"]=[]
    for start,end in INTERVALS:
        if end>len(trace) or (failed and end>=failed):continue
        a,b=[{k:v[0] for k,v in prior.read_pickle(folder/f"step_{t:06d}.pkl")["params"].items()} for t in (start,end)]
        motion=dict(start=start,end=end,**evidence.net_motion(g,a,b),
            slope_path=float(trace[start:end,0,2].sum()),center_path_over_h=float(trace[start:end,0,10].sum()),
            readout_path_over_alpha=float(trace[start:end,0,1].sum()),
            readout_net_l2=float(np.linalg.norm(b["c"]-a["c"])))
        assert motion["slope_net_rms"]<=motion["slope_path"]+1e-10
        assert motion["center_net_over_h_rms"]<=motion["center_path_over_h"]+1e-10
        endpoint["motion_intervals"].append(motion)
    prior.io.write_json(output.with_suffix(".json"),dict(provenance=provenance,lineage=lineage,
        boundary_verified=True,checkpoints=records,endpoints=[endpoint]))
    np.savez_compressed(output.with_suffix(".npz"),**arrays)
    print(group,"verified",len(trace),flush=True)
    return group


def collect(root,workers=2):
    root=Path(root);rows=study.manifest()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),[r["group"] for r in rows]))
    records=[];endpoints=[];provenance={}
    for row in rows:
        saved=json.loads((root/"analysis"/f"{row['group']}.json").read_text())
        records+=saved["checkpoints"];endpoints+=saved["endpoints"];provenance[row["group"]]=saved["provenance"]
    comparisons=[]
    indexed={(r["target"],r["seed"],r["rule"],r["step"]):r for r in records if r["step"]>=study.START}
    for name,seed,age,(arm,reference) in itertools.product(study.TARGETS,(0,1),AGES,
            (("hard_pre","ordinary"),("soft_pre","ordinary"),("frozen_pre","ordinary"),
             ("hard_pre","frozen_pre"),("soft_pre","frozen_pre"))):
        if (name,seed,arm,age) not in indexed or (name,seed,reference,age) not in indexed:continue
        a,b=[indexed[name,seed,r,age] for r in (arm,reference)]
        comparisons.append(dict(target=name,seed=seed,step=age,arm=arm,reference=reference,
            reference_over_arm_window=b["window_train_mse"]/a["window_train_mse"],
            reference_over_arm_executed=b["executed_midpoint_mse"]/a["executed_midpoint_mse"],
            reference_over_arm_refit=[y["midpoint_mse"]/x["midpoint_mse"] for x,y in zip(a["refits"],b["refits"])]))
    terminal=[r for r in records if r["step"]==study.STEPS]
    audit=dict(trajectories=len(endpoints),complete=sum(r["recorded_updates"]==study.STEPS and not r["failed_at"] for r in endpoints),
        retained_additional_case_updates=sum(r["recorded_updates"]-study.START for r in endpoints),
        checkpoint_dictionaries=len(records),refits=3*len(records),
        newly_computed_dictionaries=sum(r["step"]>=study.START for r in records),
        executed_sampling_ratios=[r["executed_fine_over_coarse"] for r in terminal],
        refit_sampling_ratios=[f["fine_over_coarse"] for r in terminal for f in r["refits"]],
        first_window_counts={level:sum(r["first_2k_window_below"][level] is not None for r in endpoints) for level in ("0.0001","1e-06","1e-08","1e-10")},
        provenance=provenance)
    for name,values in (("checkpoints",records),("endpoints",endpoints),("comparisons",comparisons),("verification",audit)):
        study.prior.io.write_json(root/"analysis"/f"{name}.json",values)
    flat=[{k:r[k] for k in ("run_id","target","seed","rule","failed_at","recorded_updates",*[f"window_{a//1000}k" for a in AGES])} for r in endpoints]
    study.prior.io.write_csv(root/"analysis"/"endpoints.csv",flat)
    print(json.dumps({k:v for k,v in audit.items() if k not in ("provenance","refit_sampling_ratios","executed_sampling_ratios")}),flush=True)
    return audit


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=study.ROOT)
    p.add_argument("--group")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    analyze_group(args.root,args.group) if args.group else collect(args.root,args.workers)
