"""Detached dictionary evidence for each independently trained slope-rule case."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import jax
import numpy as np

from . import readout_gradient_100k as study, diagnostics
from . import cosine_readout_100k_analysis as evidence
from .base_lr_100k_analysis import scores
from .phase_space_100k_analysis import mode_basis

INTERVALS = ((0,100),(100,1000),(0,1000),(1000,20000),(20000,50000),
             (50000,100000),(95000,100000),(20000,100000))


def rows_for_root(root, stage="all"):
    root = Path(root)
    rows = study.manifest() if stage in ("all","discovery") else []
    selection = root/"selection.json"
    if stage in ("all","transfer") and selection.exists():
        rows += study.manifest("transfer", json.loads(selection.read_text())["selected"])
    return rows


def analyze_group(root, group):
    root = Path(root)
    folder, output = root/study.RUN/group, root/"analysis"/group
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((folder/"configuration.json").read_text())
    rows = [r for r in rows_for_root(root) if r["group"] == group]
    assert cfg["cases"] == rows and cfg["samples"] == 7473
    assert cfg["kernel_sha256"] == study.sha(study.kernel.__file__)
    assert cfg["runner_sha256"] == study.sha(study.__file__)
    assert cfg["target_source_sha256"] == study.sha(study.data.__file__)
    assert cfg["historical_source_sha256"] == study.io.source_hash()
    provenance = dict(analysis_sha256=study.sha(__file__),
        refit_implementation_sha256=study.sha(evidence.__file__),
        latest_sha256=study.sha(folder/"latest.pkl"), trace_sha256=study.sha(folder/"trace.npz"))
    if output.with_suffix(".json").exists() and output.with_suffix(".npz").exists():
        if json.loads(output.with_suffix(".json").read_text())["provenance"] == provenance:
            return group
    final = study.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as saved:
        trace = saved["values"]
        assert tuple(saved["columns"]) == study.kernel.TRACE
    np.testing.assert_array_equal(trace, np.concatenate(final["histories"]))
    assert trace.shape[1:] == (len(rows), len(study.kernel.TRACE))
    assert np.all(final["state"]["step"] == len(trace))
    g, initial, _, _ = study.data.setup(rows[0]["target"], rows[0]["seed"])
    first = study.read_pickle(folder/"step_000000.pkl")
    assert np.all(first["step"] == 0) and np.all(first["failed_at"] == 0)
    assert all(np.count_nonzero(a) == 0 for a in jax.tree.leaves((first["m"], first["v"])))
    for key, value in initial.items():
        np.testing.assert_array_equal(first["params"][key], np.broadcast_to(value, first["params"][key].shape))
    grids = (np.linspace(-1,1,7473), diagnostics.midpoint_grid(32768), diagnostics.midpoint_grid(65536))
    targets = tuple(study.data.target(x, rows[0]["target"], np) for x in grids)
    frequencies = study.data.FREQUENCIES.get(rows[0]["target"])
    modes = mode_basis(grids[1], frequencies) if frequencies else None
    target_modes = modes@targets[1]/len(grids[1]) if modes is not None else None
    records, endpoints, arrays = [], [], {}
    for i, case in enumerate(rows):
        failed = int(final["state"]["failed_at"][i])
        endpoint, curve = scores(case, trace[:,i], failed)
        endpoint.update(rule=case["rule"], rate_cell=case["rate_cell"], stage=case["stage"])
        arrays[case["run_id"]+"_window"] = curve
        # Sparse scalar histories preserve the actual per-update diagnostics;
        # full traces remain in the immutable raw run directory.
        positions = np.unique(np.r_[np.arange(0,len(trace),200),len(trace)-1])
        arrays[case["run_id"]+"_trace_ages"] = positions+1
        arrays[case["run_id"]+"_trace_sample"] = trace[positions,i]
        own = []
        for age in study.REFIT_STEPS:
            if failed and age >= failed:
                records.append({**case,"step":age,"failed_at":failed})
                continue
            batch = study.read_pickle(folder/f"step_{age:06d}.pkl")
            state = jax.tree.map(lambda a:np.asarray(a)[i:i+1], batch)
            assert int(state["step"][0]) == age
            np.testing.assert_array_equal(state["initial_gain"][0],first["initial_gain"][i])
            np.testing.assert_allclose(state["gradient"]["gamma"][0],
                state["params"]["c"][0,1:]*state["slope_signal"][0],rtol=1e-7,atol=1e-16)
            record, values = evidence.checkpoint_evidence(case,state,age,trace[:,i],g,grids,targets,modes,target_modes)
            record.update(rule=case["rule"],rate_cell=case["rate_cell"],stage=case["stage"])
            c = state["params"]["c"][0,1:]
            gain = np.asarray(study.kernel.soft_gain(c,g.alpha[1:]))
            record.update(readout_below_floor_fraction=float(np.mean(abs(c)<study.kernel.TAU*g.alpha[1:])),
                mean_abs_readout=float(np.mean(abs(c))),negative_slope_fraction=float(np.mean(state["params"]["gamma"]<0)),
                coefficient_groups={name:dict(mean_abs=float(np.mean(abs(c[mask]))),
                    gain_quantiles=np.quantile(gain[mask],[0,.1,.5,.9,1]).tolist()) for name,mask in g.masks.items()})
            stem = f"{case['run_id']}_t{age}"
            values[stem+"_slope_signal"] = state["slope_signal"][0]
            values[stem+"_physical_slope_gradient"] = state["gradient"]["gamma"][0]
            values[stem+"_soft_gain"] = gain
            values[stem+"_initial_gain"] = state["initial_gain"][0]
            if age:
                record["last_update_diagnostics"] = dict(zip(study.kernel.TRACE[4:],map(float,trace[age-1,i,4:])))
            records.append(record)
            own.append(record)
            arrays.update(values)
        endpoint["net_motion_intervals"] = []
        for start,end in INTERVALS:
            paths = [folder/f"step_{t:06d}.pkl" for t in (start,end)]
            if all(p.exists() for p in paths) and (not failed or end<failed):
                a,b = [study.base.selected(study.read_pickle(p),i)["params"] for p in paths]
                endpoint["net_motion_intervals"].append(dict(start=start,end=end,**evidence.net_motion(g,a,b),
                    slope_sign_change_fraction=float(np.mean(np.sign(a["gamma"])!=np.sign(b["gamma"]))),
                    readout_sign_change_fraction=float(np.mean(np.sign(a["c"][1:])!=np.sign(b["c"][1:])))))
        for a,b in zip(own,own[1:]):
            left,right=[{k:arrays[f"{case['run_id']}_t{r['step']}_{k}"] for k in ("gamma","centers")} for r in (a,b)]
            b["motion_since_previous"] = dict(start=a["step"],**evidence.net_motion(g,left,right))
        endpoints.append(endpoint)
        print(case["run_id"],"verified",flush=True)
    study.io.write_json(output.with_suffix(".json"),dict(provenance=provenance,checkpoints=records,endpoints=endpoints))
    np.savez_compressed(output.with_suffix(".npz"),**arrays)
    return group


def collect(root, stage="all", workers=2):
    root = Path(root)
    rows = rows_for_root(root,stage)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group,itertools.repeat(root),groups))
    records,endpoints=[],[]
    for group in groups:
        saved=json.loads((root/"analysis"/f"{group}.json").read_text())
        records.extend(saved["checkpoints"])
        endpoints.extend(saved["endpoints"])
    assert len(endpoints)==len(rows)==len({r["run_id"] for r in endpoints})
    assert len(records)==21*len(rows)
    out=root/"analysis"
    study.io.write_json(out/f"{stage}_checkpoints.json",records)
    study.io.write_json(out/f"{stage}_endpoints.json",endpoints)
    flat=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))}|
          {"first_window_below_"+k:v for k,v in r["first_2k_window_below"].items()} for r in endpoints]
    study.io.write_csv(out/f"{stage}_endpoints.csv",flat)
    if stage=="discovery":
        independently_selected=study.select_rates(endpoints)
        assert independently_selected["selected"]==json.loads((root/"selection.json").read_text())["selected"]
    verification=dict(trajectories=len(rows),finite_endpoints=sum(not r["failed_at"] for r in endpoints),
        checkpoints=len(records),refits=sum(len(r.get("refits",[])) for r in records),
        fresh_starts=len(rows),source_sha256=study.sha(study.kernel.__file__),
        analysis_sha256=study.sha(__file__),primary_cutoff=1e-12,midpoint_points=32768,terminal_points=65536)
    study.io.write_json(out/f"{stage}_verification.json",verification)
    print(json.dumps(verification),flush=True)
    return records,endpoints


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    parser.add_argument("--stage",choices=("discovery","transfer","all"),default="all")
    parser.add_argument("--group")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.group:
        analyze_group(args.root,args.group)
    else:
        collect(args.root,args.stage,args.workers)
