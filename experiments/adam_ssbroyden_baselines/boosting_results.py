"""Separate pilot tables and stage/compute figures; never alter the width sweep."""
from itertools import product
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .boosting import VARIANTS
from .paper_results import table
from .run import write_json

LABELS={"michaud-tanh":"Two-stage tanh", "repeated-tanh":"Four-stage tanh",
        "wang-lai-sine":"Wang–Lai sine", "deepmind-fourier":"DeepMind Fourier",
        "spectrum-l10":"Spectrum + L10"}
COLORS={key:color for key,color in zip(VARIANTS,("#2458a6","#bd4b31","#1a806d","#7b4bb0","#bc7b10"))}
TARGETS=("sine","sine_mixture","runge")
TITLES=("Sine","Sine mixture","Runge")


def collect(root,final):
    from .boosting_study import complete,read
    protocol=read(root/"protocol.json");rows=[];stages=[]
    for task in protocol["tasks"]:
        if not complete(task):continue
        folder=Path(task["output"]);summary=read(folder/"summary.json");cfg=read(folder/"config.json")
        if cfg!=task["spec"] or read(folder/"source.json")!=protocol["source"]:
            raise ValueError("Result differs from the frozen pilot")
        ids=read(folder/"artifacts.json")
        row={k:summary[k] for k in ("variant","target","seed","new_updates","cumulative_updates",
            "trained_parameters","deployed_parameters","fixed_amplitudes","fixed_residual_scales",
            "new_training_seconds","cumulative_training_seconds","completed_stages","retained_stages")}
        row.update(summary["selected"]);row.update(ids)
        row.update({k:summary[k] for k in ("trained_hidden_units","deployed_hidden_units","termination")})
        row["wall_seconds"]=sum(r["total_seconds"] for r in read(folder/"execution.json"))
        rows.append(row)
        parent=read(folder/"parent-provenance.json");updates=parent["total_updates"]
        stages.append(dict(variant=cfg["variant"],target=cfg["target"],seed=cfg["seed"],stage=0,
            cumulative_updates=updates,report_l2re=summary["baseline"]["primary/report_l2re"]))
        for r in summary["stages"]:
            updates+=r["updates"]
            stages.append(dict(variant=cfg["variant"],target=cfg["target"],seed=cfg["seed"],stage=r["stage"],
                cumulative_updates=updates,report_l2re=r["selected"]["primary/report_l2re"],kept=r["kept"],
                adam_status=r["adam"]["status"],ssbroyden_status=r["ssbroyden"]["status"]))
    if final:
        expected=set(product(VARIANTS,TARGETS,(20,21,22)))
        if {(r["variant"],r["target"],r["seed"]) for r in rows}!=expected or len(rows)!=45:
            raise ValueError("Final pilot requires all 45 verified ensembles and three seeds per cell")
    return rows,stages


def statistics(rows,references):
    result=[]
    for variant,target in product(VARIANTS,TARGETS):
        values=[r["primary/report_l2re"] for r in rows if (r["variant"],r["target"])==(variant,target)]
        if not values:continue
        reference=next(r for r in references["construction"] if r["target"]==target)["selected"]["standard/report_l2re"]
        control=[r["summary"]["selected"]["standard/report_l2re"] for r in references["monolithic"] if r["target"]==target]
        result.append(dict(variant=variant,target=target,seeds=len(values),median_l2re=float(np.median(values)),
            minimum_l2re=min(values),maximum_l2re=max(values),construction_l2re=reference,
            ratio_to_construction=float(np.median(values)/reference),monolithic_median_l2re=float(np.median(control)),
            ratio_to_monolithic=float(np.median(values)/np.median(control))))
    return result


def draw(stages,references,output,final):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    output.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"}):
        for track,variants in (("tanh",list(VARIANTS)[:2]),("fourier",list(VARIANTS)[2:])):
            for axis_name in ("stage","cumulative_updates"):
                fig,axes=plt.subplots(1,3,figsize=(9.,3.5),sharey=True)
                for ax,target,title in zip(axes,TARGETS,TITLES):
                    for variant in variants:
                        selected=[r for r in stages if (r["variant"],r["target"])==(variant,target)]
                        if axis_name=="stage":
                            points=[]
                            for step in sorted({r["stage"] for r in selected}):
                                values=[r["report_l2re"] for r in selected if r["stage"]==step]
                                points.append((step,np.median(values),min(values),max(values)))
                            if points:
                                x,median,lo,hi=np.array(points).T
                                ax.plot(x,median,"o-",color=COLORS[variant],ms=3,lw=1.4)
                                ax.fill_between(x,lo,hi,color=COLORS[variant],alpha=.12,lw=0)
                        else:
                            for seed in (20,21,22):
                                values=sorted((r for r in selected if r["seed"]==seed),key=lambda r:r["stage"])
                                ax.plot([r[axis_name] for r in values],[r["report_l2re"] for r in values],
                                        "o-",color=COLORS[variant],ms=2.5,lw=1.,alpha=.65)
                    reference=next(r for r in references["construction"] if r["target"]==target)
                    control=[r["summary"]["selected"]["standard/report_l2re"] for r in references["monolithic"] if r["target"]==target]
                    ax.axhline(reference["selected"]["standard/report_l2re"],color="black",ls=":",lw=1.5)
                    ax.axhline(np.median(control),color="#777777",ls="--",lw=1.)
                    ax.set(title=title,yscale="log",xlabel="Added correction stages" if axis_name=="stage" else "Cumulative updates (including parent)")
                    if axis_name=="stage":ax.set_xticks(range(4))
                    else:ax.ticklabel_format(axis="x",style="sci",scilimits=(0,0))
                    ax.grid(alpha=.18)
                axes[0].set_ylabel(r"Report relative $L^2$ error")
                handles=[Line2D([],[],color=COLORS[v],marker="o",ms=3,label=LABELS[v]) for v in variants]
                handles.extend([Line2D([],[],color="#777777",ls="--",label="Joint SSBroyden, width 512"),
                                Line2D([],[],color="black",ls=":",label="Construction + scaled SVD, width 512")])
                fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.055),ncol=2 if track=="tanh" else 3,frameon=False,fontsize=8)
                text="Three seeds per cell" if final else "Pilot in progress; incomplete seed coverage"
                text+=" (median and range)" if axis_name=="stage" else " (individual seed curves)"
                text+="; ordinary FP64 evaluation; additional per-stage compute."
                fig.text(.5,.01,text,ha="center",fontsize=7.5)
                fig.subplots_adjust(left=.085,right=.99,top=.92,bottom=.32,wspace=.18)
                for ext in ("png","pdf","svg"):fig.savefig(output/f"{track}-vs-{axis_name}.{ext}",dpi=220,bbox_inches="tight")
                plt.close(fig)


def publish(root,final):
    import wandb
    rows,stages=collect(root,final)
    references=json.loads((root/"references.json").read_text())
    output=root/"analysis";output.mkdir(exist_ok=True)
    stats=statistics(rows,references)
    for name,data in (("per-seed-results",rows),("stages",stages),("seed-statistics",stats)):
        if data:table(output/name,data)
    if stages:draw(stages,references,output,final)
    idpath=root/"analysis-wandb-id.txt"
    runid=idpath.read_text().strip() if idpath.exists() else uuid4().hex[:12]
    idpath.write_text(runid+"\n")
    wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",id=runid,resume="allow",
        dir=str(root),group=root.name+"-analysis",job_type="boosting-analysis",name=root.name+"-summary")
    wb.summary.update(dict(verified=len(rows),expected=45,status="complete" if final else "running",
        primary_evaluation="Ordinary FP64; merged shallow tanh for the tanh track",
        caveat="Additional per-stage compute; Fourier architectures are a separate comparison"))
    if stats:
        columns=list(stats[0])
        wb.log(dict(results=wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in stats])))
        wb.log({p.stem:wandb.Image(str(p)) for p in output.glob("*.png")})
    artifact=wandb.Artifact("boosting-analysis-"+runid,type="analysis")
    artifact.add_file(str(root/"protocol.json"));artifact.add_file(str(root/"references.json"))
    for path in output.glob("*"):
        if path.is_file():artifact.add_file(str(path),name="analysis/"+path.name)
    artifact=wb.log_artifact(artifact,aliases=["final" if final else "latest"]);artifact.wait()
    write_json(root/"analysis-artifact.json",dict(run_url=wb.url,artifact=artifact.qualified_name,verified=len(rows)))
    wb.finish()
