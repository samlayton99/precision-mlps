"""Verified parameter-efficiency figures for the fixed tanh boosting sweep."""
import hashlib
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np

from .boosting_study import TARGETS, SEEDS, complete, read
from .boosting_width_study import WIDTHS
from .paper_results import table
from .run import write_json

METHODS=("construction","ssbroyden","boost-2","boost-4")
LABELS=("Construction + SVD","Joint SSBroyden","Boosting: 2 stages","Boosting: 4 stages")
COLORS=("#222222","#818181","#2458a6","#bd4b31")
TITLES=("Sine","Sine mixture","Runge")
THRESHOLDS=(1e-6,1e-8,1e-10,1e-12,1e-14,1e-15)


def coverage(rows):
    expected=set(product((2,4),TARGETS,WIDTHS,SEEDS))
    keys=[(r["total_stages"],r["target"],r["width"],r["seed"]) for r in rows if r["method"].startswith("boost-")]
    if len(keys)!=198 or set(keys)!=expected:
        raise ValueError("Final figure requires 198 verified boosting endpoints and three seeds per cell")


def collect(root,final=False):
    protocol=read(root/"protocol.json");references=read(root/"references.json")
    rows=[];sequences=[]
    for task in protocol["tasks"]:
        if not complete(task):continue
        folder=Path(task["output"]);cfg=read(folder/"config.json")
        if cfg!=task["spec"] or read(folder/"source.json")!=protocol["source"]:
            raise ValueError("Result differs from the frozen width sweep")
        ids=read(folder/"artifacts.json");verification=read(folder/"verification.json")
        execution=read(folder/"execution.json")
        sequences.append(dict(name=task["name"],new_parent=task["new_parent"],
            imported_corrections=task["imported_corrections"],
            campaign_worker_seconds=sum(r["total_seconds"] for r in execution)))
        for count in cfg["endpoint_stages"]:
            endpoint=folder/"endpoints"/f"stages-{count}"
            summary=read(endpoint/"summary.json")
            replay=verification["endpoint_verification"][str(count)]
            row={k:summary[k] for k in ("target","seed","width","total_stages","component_width",
                "nominal_parameters","deployed_width","deployed_parameters","trained_parameters",
                "completed_corrections","retained_corrections","cumulative_updates","correction_updates",
                "cumulative_training_seconds","imported_correction_updates","fresh_correction_updates","termination")}
            if (row["width"]!=count*cfg["component_width"] or row["deployed_parameters"]>row["nominal_parameters"]):
                raise ValueError("Endpoint model capacity differs")
            model=ids["endpoints"][str(count)]
            row.update(method=f"boost-{count}",sequence=task["name"],model=model,
                model_url="https://forge.coreweave.com/wandb/"+model.split("/")[0]+"/"+model.split("/")[1]+
                          "/artifacts/model/"+model.split("/")[2].replace(":","/"),
                checkpoint=str(endpoint/"best-validation.npz"),
                checkpoint_sha256=hashlib.sha256((endpoint/"best-validation.npz").read_bytes()).hexdigest(),
                parameters_sha256=replay["parameters_sha256"],
                imported_from=cfg.get("import_from"),
                train_l2re=replay["selected"]["primary/train_l2re"],
                validation_l2re=replay["selected"]["primary/validation_l2re"],
                report_l2re=replay["selected"]["primary/report_l2re"],available=True)
            rows.append(row)
    if final:coverage(rows)
    for reference in references["monolithic"]:
        summary=reference["summary"];width=reference["width"]
        metrics=reference["verification"]["selected"]
        rows.append(dict(method="ssbroyden",target=reference["target"],width=width,seed=reference["seed"],
            nominal_parameters=3*width+1,deployed_width=width,deployed_parameters=3*width+1,available=True,
            train_l2re=metrics["standard/train_l2re"],validation_l2re=metrics["standard/validation_l2re"],
            report_l2re=metrics["standard/report_l2re"],model=reference["artifacts"]["model"],
            checkpoint=str(Path(reference["path"])/"best-validation.npz"),
            checkpoint_sha256=reference["checkpoint_sha256"],cumulative_updates=summary["total_updates"],
            cumulative_training_seconds=summary["warmup_seconds"]+summary["optimizer_seconds"]))
    for reference in references["construction"]:
        width=reference["width"];metrics=reference["selected"]
        row=dict(method="construction",target=reference["target"],width=width,seed=None,
            nominal_parameters=3*width+1,deployed_width=width,deployed_parameters=3*width+1,
            solved_coefficients=width+1,available=metrics is not None,status=reference["status"])
        if metrics:
            row.update(train_l2re=metrics["standard/train_l2re"],validation_l2re=metrics["standard/validation_l2re"],
                report_l2re=metrics["standard/report_l2re"],checkpoint=reference["path"],
                checkpoint_sha256=reference["checkpoint_sha256"])
        rows.append(row)
    for row in rows:
        if row["available"] and any(not np.isfinite(row[k]) or row[k]<0 for k in ("train_l2re","validation_l2re","report_l2re")):
            raise ValueError("Invalid replayed endpoint metric")
    return rows,sequences


def statistics(rows):
    stats=[]
    for method,target,width in product(METHODS,TARGETS,WIDTHS):
        cell=[r for r in rows if (r["method"],r["target"],r["width"])==(method,target,width)]
        required=1 if method=="construction" else 3
        valid=[r for r in cell if r["available"]]
        if len(valid)!=required:continue
        if method!="construction" and {r["seed"] for r in valid}!=set(SEEDS):
            raise ValueError("Mismatched seeds in width cell")
        values=[r["report_l2re"] for r in valid]
        stats.append(dict(method=method,target=target,width=width,nominal_parameters=3*width+1,
            seeds=0 if method=="construction" else 3,median_l2re=float(np.median(values)),
            minimum_l2re=min(values),maximum_l2re=max(values),
            minimum_deployed_parameters=min(r["deployed_parameters"] for r in valid),
            maximum_deployed_parameters=max(r["deployed_parameters"] for r in valid)))
    return stats


def thresholds(stats,final):
    rows=[]
    for method,target,threshold in product(METHODS,TARGETS,THRESHOLDS):
        values=[r for r in stats if (r["method"],r["target"])==(method,target)]
        hits=[r for r in values if r["median_l2re"]<=threshold]
        best=min(hits,key=lambda r:r["width"]) if hits else None
        rows.append(dict(method=method,target=target,threshold=threshold,
            status="attained_on_tested_grid" if best else "unreached" if final and values else "unavailable",
            smallest_tested_width=best["width"] if best else None,
            nominal_parameters=best["nominal_parameters"] if best else None,
            median_l2re=best["median_l2re"] if best else None,
            minimum_deployed_parameters=best["minimum_deployed_parameters"] if best else None,
            maximum_deployed_parameters=best["maximum_deployed_parameters"] if best else None,
            tested_widths=[r["width"] for r in values]))
    return rows


def draw(rows,stats,output,final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    output.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"}):
        for view in ("width","width-small","retained-parameters"):
            fig,axes=plt.subplots(1,3,figsize=(10.8,3.5),sharey=True)
            for ax,target,title in zip(axes,TARGETS,TITLES):
                for method,color in zip(METHODS,COLORS):
                    selected=sorted((r for r in stats if (r["method"],r["target"])==(method,target)),key=lambda r:r["width"])
                    if view=="retained-parameters" and method.startswith("boost-"):
                        samples=[r for r in rows if r["available"] and (r["method"],r["target"])==(method,target)]
                        ax.scatter([r["deployed_parameters"] for r in samples],[r["report_l2re"] for r in samples],
                            color=color,s=13,marker="o" if method=="boost-2" else "^",alpha=.6,linewidths=0)
                        continue
                    x=[r["nominal_parameters"] if view=="retained-parameters" else r["width"] for r in selected]
                    ax.plot(x,[r["median_l2re"] for r in selected],marker="o",color=color,ms=3,lw=1.4,
                            linestyle="--" if method=="ssbroyden" else "-")
                    if method!="construction":
                        ax.fill_between(x,[r["minimum_l2re"] for r in selected],[r["maximum_l2re"] for r in selected],
                                        color=color,alpha=.13,lw=0)
                ax.set(title=title,yscale="log",xlabel="Retained scalar parameters" if view=="retained-parameters" else "Nominal hidden neurons")
                if view=="width-small":ax.set_xlim(0,132);ax.set_xticks([8,32,64,96,128])
                elif view=="width":ax.set_xlim(0,1050);ax.set_xticks([0,256,512,768,1024])
                else:ax.set_xlim(0,3150);ax.set_xticks([0,768,1536,2304,3072])
                ax.grid(alpha=.18)
            axes[0].set_ylabel(r"Report relative $L^2$ error")
            handles=[Line2D([],[],color=c,marker="o",ms=3,label=l,ls="--" if m=="ssbroyden" else "-")
                     for m,c,l in zip(METHODS,COLORS,LABELS)]
            fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=8)
            note="Three seeds: median and range" if view!="retained-parameters" else "Boosting: individual seeds at actual model size; joint training: median and range"
            if not final:note="IN PROGRESS; "+note
            fig.text(.5,.01,note+". Ordinary FP64; 10k Adam + up to 30k SSBroyden per component.",ha="center",fontsize=7)
            fig.subplots_adjust(left=.075,right=.99,top=.92,bottom=.28,wspace=.18)
            for ext in ("png","pdf","svg"):fig.savefig(output/f"boosting-{view}.{ext}",dpi=240,bbox_inches="tight")
            plt.close(fig)


def publish(root,final):
    import wandb
    rows,sequences=collect(root,final);stats=statistics(rows);limits=thresholds(stats,final)
    output=root/"analysis";output.mkdir(exist_ok=True)
    for name,data in (("per-seed-results",rows),("sequences",sequences),("seed-statistics",stats),("thresholds",limits)):
        table(output/name,data)
    draw(rows,stats,output,final)
    idpath=root/"analysis-wandb-id.txt"
    runid=idpath.read_text().strip() if idpath.exists() else uuid4().hex[:12]
    idpath.write_text(runid+"\n")
    wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",id=runid,resume="allow",
        dir=str(root),group=root.name,job_type="boosting-width-analysis",name=root.name+"-summary")
    count=sum(r["method"].startswith("boost-") for r in rows)
    wb.summary.update(dict(verified=count,expected=198,verified_sequences=len(sequences),expected_sequences=117,
        status="complete" if final else "running",campaign_worker_seconds=sum(r["campaign_worker_seconds"] for r in sequences),
        primary_evaluation="Ordinary merged FP64, best validation; exploratory report grid",
        parameter_count="3W+1 includes geometry; construction solves W+1 readout coefficients",
        caveat="Additional compute per component; imported work counted in method cost and executed once"))
    for label,data in (("results",stats),("thresholds",limits)):
        if data:
            columns=list(data[0]);wb.log({label:wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in data])})
    wb.log({p.stem:wandb.Image(str(p)) for p in output.glob("*.png")})
    artifact=wandb.Artifact("boosting-width-analysis-"+runid,type="analysis")
    artifact.add_file(str(root/"protocol.json"));artifact.add_file(str(root/"references.json"))
    for path in output.glob("*"):
        if path.is_file():artifact.add_file(str(path),name="analysis/"+path.name)
    artifact=wb.log_artifact(artifact,aliases=["final" if final else "latest"]);artifact.wait()
    write_json(root/"analysis-artifact.json",dict(run_url=wb.url,artifact=artifact.qualified_name,verified=count))
    wb.finish()
