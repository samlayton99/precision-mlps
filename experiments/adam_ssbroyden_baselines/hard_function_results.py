"""Verified model selection, untouched-grid evaluation, and parameter curves."""
import argparse
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .hard_function_study import (CAMPAIGN, METHODS, SEEDS, TARGETS, WIDTHS,
    file_hash, read, report_grid, require_gpu)
from .paper_results import table
from .run import digest_arrays, source_record, target, write_json
from .theorem_svd import relative_error

LABELS=("Construction + SVD","Joint SSBroyden","Boosting: 2 stages","Boosting: 4 stages")
COLORS=("#222222","#818181","#2458a6","#bd4b31")
THRESHOLDS=(1e-6,1e-8,1e-10,1e-12,1e-14)


def complete(task,source):
    folder=Path(task["output"])
    if not all((folder/n).exists() for n in ("verification.json","summary.json","artifacts.json")):return False
    verified=read(folder/"verification.json");ids=read(folder/"artifacts.json")
    if not verified["verified"] or any(verified.get(k)!=ids[k] for k in ("model","state")):return False
    if read(folder/"config.json")!=task["spec"] or read(folder/"source.json")!=source:
        raise ValueError("Case differs from frozen protocol: "+task["name"])
    if read(folder/"summary.json")["status"] in ("active","rung_complete","resource_interrupted"):return False
    for count in task["spec"].get("endpoint_stages",[]):
        endpoint=verified.get("endpoint_verification",{}).get(str(count),{})
        if not endpoint.get("verified") or endpoint.get("model")!=ids.get("endpoints",{}).get(str(count)):return False
    return True


def collect(root):
    protocol=read(root/"protocol.json");rows=[];verified_parents=verified_sequences=0
    for kind in ("parents","sequences"):
        for task in protocol[kind]:
            if not complete(task,protocol["source"]):continue
            folder=Path(task["output"]);cfg=task["spec"]
            verified=read(folder/"verification.json");ids=read(folder/"artifacts.json")
            if kind=="parents":
                verified_parents+=1
                if cfg["width"] not in WIDTHS:continue
                s=read(folder/"summary.json");m=verified["selected"]
                records=[dict(method="joint",width=cfg["width"],deployed_parameters=3*cfg["width"]+1,
                    model=ids["model"],checkpoint=str(folder/"best-validation.npz"),parameter_key="parameters",
                    parameter_hash=verified["parameters_sha256"],
                    train_l2re=m["standard/train_l2re"],validation_l2re=m["standard/validation_l2re"],
                    updates=s["total_updates"],training_seconds=s["warmup_seconds"]+s["optimizer_seconds"],
                    termination=s["status"],stage_terminations=[s["status"]])]
            else:
                verified_sequences+=1;records=[]
                for count in cfg["endpoint_stages"]:
                    endpoint=folder/"endpoints"/f"stages-{count}";s=read(endpoint/"summary.json")
                    m=verified["endpoint_verification"][str(count)]["selected"]
                    records.append(dict(method=f"boost-{count}",width=s["width"],
                        deployed_parameters=s["deployed_parameters"],model=ids["endpoints"][str(count)],
                        checkpoint=str(endpoint/"best-validation.npz"),parameter_key="merged_parameters",
                        parameter_hash=verified["endpoint_verification"][str(count)]["parameters_sha256"],
                        train_l2re=m["primary/train_l2re"],validation_l2re=m["primary/validation_l2re"],
                        updates=s["cumulative_updates"],training_seconds=s["cumulative_training_seconds"],
                        termination=s["termination"],stage_terminations=[r["ssbroyden"]["status"] for r in s["stages"]],
                        retained_corrections=s["retained_corrections"]))
            for row in records:rows.append(dict(row,target=cfg["target"],seed=cfg["seed"],available=True))
    ref=root/"construction";reference_cells=0
    if (ref/"verification.json").exists() and read(ref/"verification.json")["verified"]:
        if read(ref/"source.json")!=protocol["source"]:raise ValueError("Construction source differs")
        artifact=read(ref/"artifacts.json")["model"]
        if read(ref/"verification.json").get("model")!=artifact:raise ValueError("Construction artifact changed")
        for r in read(ref/"selected.json"):
            reference_cells+=1
            row=dict(method="construction",target=r["target"],seed=None,width=r["width"],
                     deployed_parameters=3*r["width"]+1,available=r["status"]=="complete",termination=r["status"])
            if row["available"]:
                row.update(checkpoint=str(ref/r["model"]),parameter_key="parameters",model=artifact,
                    parameter_hash=r["parameter_hash"],
                    train_l2re=r["train_l2re"],validation_l2re=r["validation_l2re"],
                    bandwidth=r["bandwidth"],rank=r["rank"],updates=0,training_seconds=None)
            rows.append(row)
    for row in rows:
        row.update(id=f"{row['method']}-{row['target']}-w{row['width']}-s{row['seed']}",
                   nominal_parameters=3*row["width"]+1)
        if row["available"]:
            row["checkpoint_sha256"]=file_hash(row["checkpoint"])
            with np.load(row["checkpoint"],allow_pickle=False) as saved:
                p=saved[row["parameter_key"]]
                if (p.dtype!=np.float64 or p.size!=row["deployed_parameters"] or not np.isfinite(p).all()
                        or digest_arrays(p)!=row["parameter_hash"]):raise ValueError("Checkpoint differs from verified parameters")
            if row["deployed_parameters"]>row["nominal_parameters"]:raise ValueError("Model exceeds nominal capacity")
            if any(not np.isfinite(row[k]) or row[k]<0 for k in ("train_l2re","validation_l2re")):
                raise ValueError("Invalid validation evidence")
    keys=[(r["method"],r["target"],r["width"],r["seed"]) for r in rows if r["method"]!="construction"]
    expected=set(product(METHODS[1:],TARGETS,WIDTHS,SEEDS))
    if len(keys)!=len(set(keys)) or not set(keys)<=expected:raise ValueError("Duplicate or unexpected endpoint")
    missing=sorted(expected-set(keys))
    status=dict(expected=504,verified=len(keys),verified_parents=verified_parents,expected_parents=210,
        verified_sequences=verified_sequences,expected_sequences=189,
        construction_cells=reference_cells,expected_construction_cells=56,
        complete=not missing and reference_cells==56,missing_endpoints=missing)
    return rows,status


def select_budgets(rows):
    """Selection uses validation only, and counts actual deployed parameters."""
    selections=[]
    for method,name,width in product(METHODS,TARGETS,WIDTHS):
        for seed in (None,) if method=="construction" else SEEDS:
            eligible=[r for r in rows if r["available"] and (r["method"],r["target"],r["seed"])==(method,name,seed)
                      and r["deployed_parameters"]<=3*width+1]
            if not eligible:continue
            best=min(eligible,key=lambda r:(r["validation_l2re"],r["deployed_parameters"],r["id"]))
            selections.append(dict(method=method,target=name,seed=seed,budget=3*width+1,
                id=best["id"],actual_parameters=best["deployed_parameters"],validation_l2re=best["validation_l2re"]))
    return selections


def statistics(rows,selections):
    lookup={r["id"]:r for r in rows};stats=[]
    for method,name,width in product(METHODS,TARGETS,WIDTHS):
        picked=[s for s in selections if (s["method"],s["target"],s["budget"])==(method,name,3*width+1)]
        expected={None} if method=="construction" else set(SEEDS)
        if {s["seed"] for s in picked}!=expected:continue
        values=[lookup[s["id"]]["report_l2re"] for s in picked]
        stats.append(dict(method=method,target=name,budget=3*width+1,seeds=len(expected),
            median_l2re=float(np.median(values)),minimum_l2re=min(values),maximum_l2re=max(values),
            minimum_actual_parameters=min(s["actual_parameters"] for s in picked),
            maximum_actual_parameters=max(s["actual_parameters"] for s in picked)))
    return stats


def thresholds(stats,complete):
    rows=[]
    for method,name,threshold in product(METHODS,TARGETS,THRESHOLDS):
        values=[r for r in stats if (r["method"],r["target"])==(method,name)]
        passing=[r for r in values if r["median_l2re"]<=threshold]
        best=min(passing,key=lambda r:r["budget"]) if passing else None
        rows.append(dict(method=method,target=name,threshold=threshold,
            status="attained_on_tested_grid" if best else "unreached" if complete else "incomplete",
            budget=best["budget"] if best else None,median_l2re=best["median_l2re"] if best else None,
            minimum_actual_parameters=best["minimum_actual_parameters"] if best else None,
            maximum_actual_parameters=best["maximum_actual_parameters"] if best else None))
    return rows


def draw(rows,selections,stats,output,complete,metric="report_l2re"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    output.mkdir(exist_ok=True)
    lookup={r["id"]:r for r in rows}
    positive=[r[metric] for r in rows if r["available"] and r[metric]>0] or [1e-16,1.]
    limits=(min(positive)/2,max(positive)*2)
    panels=(("chirp",TARGETS[:3],("Chirp: a = 4","Chirp: a = 8","Chirp: a = 16")),
            ("ripple",TARGETS[3:6],("Ripple: k = 10","Ripple: k = 20","Ripple: k = 40")),
            ("combined",TARGETS[6:],("Chirp a = 8 + ripple k = 20",)))
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
            "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"}):
        for family,names,titles in panels:
            for small in (False,True):
                fig,axes=plt.subplots(1,len(names),figsize=(3.8*len(names),3.5),squeeze=False,sharey=True)
                for ax,name,title in zip(axes[0],names,titles):
                    for method,color in zip(METHODS,COLORS):
                        for seed in (None,) if method=="construction" else SEEDS:
                            picked=[s for s in selections if (s["method"],s["target"],s["seed"])==(method,name,seed)]
                            ax.plot([s["budget"] for s in picked],[lookup[s["id"]][metric] for s in picked],
                                    color=color,alpha=.25,lw=.7)
                        cell=[r for r in stats if (r["method"],r["target"])==(method,name)]
                        ax.plot([r["budget"] for r in cell],[r["median_l2re"] for r in cell],
                            marker="o",color=color,ms=3,lw=1.5,ls="--" if method=="joint" else "-")
                        ax.fill_between([r["budget"] for r in cell],[r["minimum_l2re"] for r in cell],
                            [r["maximum_l2re"] for r in cell],color=color,alpha=.09,lw=0)
                        raw=[r for r in rows if r["available"] and (r["method"],r["target"])==(method,name)]
                        ax.scatter([r["deployed_parameters"] for r in raw],[r[metric] for r in raw],
                                   s=6,color=color,alpha=.3,zorder=2)
                    ax.set(title=title,yscale="log",ylim=limits,
                           xlabel="Parameter budget (FP64 scalars)",xlim=(0,400 if small else 3150))
                    if not any(r["available"] and r["target"]==name for r in rows):
                        ax.text(.5,.5,"Awaiting verified results",ha="center",transform=ax.transAxes,fontsize=8)
                    ax.set_xticks((0,100,200,300,400) if small else (0,768,1536,2304,3072))
                    ax.grid(alpha=.18)
                axes[0,0].set_ylabel("Held-out relative L2 error" if metric=="report_l2re" else "Validation relative L2 error")
                handles=[Line2D([],[],color=c,label=l,lw=1.5,ls="--" if m=="joint" else "-")
                         for m,c,l in zip(METHODS,COLORS,LABELS)]
                fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.07),ncol=2 if len(names)==1 else 4,
                           frameon=False,fontsize=7.5)
                note="Three seeds: median and range; selection uses validation only. Dots: actual retained size."
                if not complete:note="PARTIAL RESULTS. "+note
                fig.text(.5,.015,note,ha="center",fontsize=6 if len(names)==1 else 7)
                fig.subplots_adjust(left=.14 if len(names)==1 else .065,right=.99,top=.91,bottom=.31,wspace=.2)
                stem=family+"-parameters"+("-small" if small else "")
                for ext in ("png","pdf","svg"):fig.savefig(output/(stem+"."+ext),dpi=220,bbox_inches="tight")
                plt.close(fig)


def finish(root,online=True):
    require_gpu()
    if not (root/"training-closed.json").exists():raise ValueError("Close training before held-out evaluation")
    if read(root/"protocol.json")["source"]!=source_record():raise ValueError("Final evaluation source differs")
    rows,status=collect(root);selections=select_budgets(rows)
    output=root/"analysis";output.mkdir(exist_ok=True)
    frozen=dict(models=rows,selections=selections,source=source_record())
    path=output/"frozen-selection.json"
    if path.exists() and read(path)!=frozen:raise ValueError("Selection changed after reporting began")
    write_json(path,frozen)
    xs=report_grid();np.savez(output/"report-grid.npz",x=xs)
    grid=jnp.asarray(xs);ys={name:target(name,grid) for name in TARGETS};cache={}
    for row in rows:
        if not row["available"]:continue
        if file_hash(row["checkpoint"])!=row["checkpoint_sha256"]:raise ValueError("Frozen checkpoint changed")
        with np.load(row["checkpoint"],allow_pickle=False) as saved:p=saved[row["parameter_key"]]
        if p.dtype!=np.float64 or p.size!=row["deployed_parameters"] or not np.isfinite(p).all():
            raise ValueError("Invalid deployed FP64 model")
        key=(row["target"],digest_arrays(p))
        if key not in cache:cache[key]=float(relative_error(jnp.asarray(p),grid,ys[row["target"]]))
        row["report_l2re"]=cache[key]
        if not np.isfinite(row["report_l2re"]) or row["report_l2re"]<0:raise ValueError("Invalid report error")
        row["parameter_hash"]=key[1]
    stats=statistics(rows,selections);limits=thresholds(stats,status["complete"])
    for name,data in (("per-seed-results",rows),("budget-selections",selections),
                      ("seed-statistics",stats),("thresholds",limits)):
        table(output/name,data)
    status.update(report_grid_sha256=digest_arrays(xs),selection_sha256=file_hash(path),
                  source_revision=source_record()["commit"])
    write_json(output/"status.json",status)
    draw(rows,selections,stats,output,status["complete"])
    if online:
        import wandb
        with wandb.init(entity="hazy-research",project="precision-mlps-baselines",group=CAMPAIGN,
                name=CAMPAIGN+"-summary",job_type="hard-functions-analysis",dir=str(root)) as wb:
            wb.summary.update({k:v for k,v in status.items() if k!="missing_endpoints"})
            for path in output.glob("*.png"):wb.log({path.stem:wandb.Image(str(path))})
            artifact=wandb.Artifact(CAMPAIGN+"-analysis",type="analysis")
            for name in ("protocol.json","training-closed.json","jobs.json"):
                if (root/name).exists():artifact.add_file(str(root/name),name=name)
            for path in sorted(output.iterdir()):
                if path.is_file():artifact.add_file(str(path),name="analysis/"+path.name)
            uploaded=wb.log_artifact(artifact,aliases=["final" if status["complete"] else "partial"]);uploaded.wait()
            status.update(wandb_url=wb.url,artifact=uploaded.qualified_name)
    write_json(output/"status.json",status)
    return status


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--status",action="store_true")
    args=p.parse_args()
    if args.status:print(collect(args.root)[1],flush=True)
    else:print(finish(args.root),flush=True)
