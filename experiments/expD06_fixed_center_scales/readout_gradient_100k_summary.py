"""Numeric comparisons for the bounded campaign; does not author its report."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import readout_gradient_100k as study


def summarize(root):
    root=Path(root)
    endpoints=json.loads((root/"analysis/all_endpoints.json").read_text())
    records=json.loads((root/"analysis/all_checkpoints.json").read_text())
    selected=json.loads((root/"selection.json").read_text())["selected"]
    manifest={r["run_id"]:r for r in study.manifest()+study.manifest("transfer",selected)}
    endpoints=[{**manifest[r["run_id"]],**r} for r in endpoints]
    checkpoints={(r["run_id"],r["step"]):r for r in records}
    cases=[]
    for group in dict.fromkeys(r["group"] for r in endpoints):
        with np.load(root/study.RUN/group/"trace.npz") as saved:
            trace=saved["values"]
        cfg=json.loads((root/study.RUN/group/"configuration.json").read_text())
        for endpoint in (r for r in endpoints if r["group"]==group):
            rid=endpoint["run_id"]
            index=next(i for i,r in enumerate(cfg["cases"]) if r["run_id"]==rid)
            row={k:endpoint[k] for k in ("run_id","group","target","seed","rule","rate_cell","stage","failed_at")}
            row["selected"]=row["rate_cell"]==selected[row["rule"]]
            if row["failed_at"]:
                cases.append(row)
                continue
            own={t:checkpoints[rid,t] for t in (1000,20000,50000,100000)}
            final=own[100000]
            row.update({f"window_{k}k":endpoint[f"window_{k}k"] for k in (20,50,100)})
            row.update(executed_100k=final["executed_midpoint_mse"],
                refit_100k=final["refits"][1]["midpoint_mse"],
                executed_over_refit=final["executed_midpoint_mse"]/final["refits"][1]["midpoint_mse"],
                scale_quantiles=final["lambda_quantiles"],activity_scale_quantiles=final["activity_weighted_lambda_quantiles"],
                negative_slope_fraction=final["negative_slope_fraction"],
                small_readout_fraction=final["readout_below_floor_fraction"],
                refits=final["refits"],first_window_below=endpoint["first_2k_window_below"],
                executed_sampling_ratio=final["executed_fine_over_coarse"],
                refit_improvement_20k_to_100k=[a["midpoint_mse"]/b["midpoint_mse"] for a,b in zip(own[20000]["refits"],final["refits"])],
                refit_improvement_50k_to_100k=[a["midpoint_mse"]/b["midpoint_mse"] for a,b in zip(own[50000]["refits"],final["refits"])])
            for begin,end,label in ((0,100,"startup"),(50000,100000,"late"),(95000,100000,"last5k")):
                net=next(r for r in endpoint["net_motion_intervals"] if (r["start"],r["end"])==(begin,end))
                path=next(r for r in endpoint["travel_intervals"] if (r["start"],r["end"])==(begin,end))
                row[label+"_motion"]={**net,**path}
            row["startup_path_fraction"]=row["startup_motion"]["slope_path"]/final["lambda_path"]
            row["late_diagnostics"]=dict(zip(study.kernel.TRACE[4:],map(float,trace[-2000:,index,4:].mean(axis=0))))
            row["early_diagnostics"]=dict(zip(study.kernel.TRACE[4:],map(float,trace[:100,index,4:].mean(axis=0))))
            cases.append(row)
    indexed={(r["target"],r["seed"],r["rule"],r["rate_cell"]):r for r in cases}
    comparisons=[]

    def compare(kind,reference,arm):
        result=dict(kind=kind,target=arm["target"],seed=arm["seed"],reference=reference["run_id"],arm=arm["run_id"])
        if not reference["failed_at"] and not arm["failed_at"]:
            for key in ("window_20k","window_50k","window_100k","refit_100k"):
                result["reference_over_arm_"+key]=reference[key]/arm[key]
        comparisons.append(result)

    for name,seed,rule in itertools.product(study.DISCOVERY,(0,1),study.kernel.RULES):
        for reference,arm in (("R0","Rlow"),("R0","Rhigh"),("R0","Rh"),("R0","Gsmall"),
                              ("Rh","Bothsmall"),("Gsmall","Bothsmall")):
            compare("rate",indexed[name,seed,rule,reference],indexed[name,seed,rule,arm])
    for name,seed,cell,rule in itertools.product(study.DISCOVERY,(0,1),[c[0] for c in study.RATE_CELLS],study.kernel.RULES[1:]):
        compare("common_rate",indexed[name,seed,"ordinary",cell],indexed[name,seed,rule,cell])
    for name,seed,rule in itertools.product(study.DISCOVERY+study.TRANSFER,(0,1),study.kernel.RULES[1:]):
        if selected[rule] is not None and selected["ordinary"] is not None:
            compare("selected",indexed[name,seed,"ordinary",selected["ordinary"]],indexed[name,seed,rule,selected[rule]])
    values=[r for r in cases if not r["failed_at"]]
    audit=dict(cases=len(cases),selected_cases=sum(r["selected"] for r in cases),
        executed_sampling_ratio_range=[min(r["executed_sampling_ratio"] for r in values),max(r["executed_sampling_ratio"] for r in values)],
        refit_sampling_ratio_range=[min(f["fine_over_coarse"] for r in values for f in r["refits"]),max(f["fine_over_coarse"] for r in values for f in r["refits"])],
        first_window_counts={level:sum(r["first_window_below"][level] is not None for r in values) for level in ("0.0001","1e-06","1e-08","1e-10")},
        selected_first_window_counts={level:sum(r["selected"] and r["first_window_below"][level] is not None for r in values) for level in ("0.0001","1e-06","1e-08","1e-10")},
        source_sha256=study.sha(__file__))
    result=dict(audit=audit,cases=cases,comparisons=comparisons)
    study.io.write_json(root/"analysis/summary.json",result)
    print(json.dumps(audit),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    summarize(parser.parse_args().root)
