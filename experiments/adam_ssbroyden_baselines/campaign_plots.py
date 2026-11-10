"""Verified confirmation coverage and standalone FP64 comparison figures."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .campaign_study import TARGETS,WIDTHS
from .run import write_json

METHODS=("ssbroyden","lbfgs","soap","muon","adam")
LABELS=dict(ssbroyden="Adam → SSBroyden",lbfgs="Adam → L-BFGS",soap="SOAP",muon="Muon + Adam",adam="Adam")
COLORS=dict(ssbroyden="#0072B2",lbfgs="#D55E00",soap="#009E73",muon="#CC79A7",adam="#E69F00")
TITLES=dict(sine=r"$\sin(2\pi x)$",sine_mixture="Sine mixture",runge=r"$1/(1+25x^2)$")


def collect(root):
    rows=[];coverage=[]
    manifest=root/"confirmation.json"
    if not manifest.exists():
        expected=[dict(method=m,target=t,width=w,seed=s,output=None)
                  for s in (2,3,4) for t in TARGETS for w in WIDTHS for m in METHODS]
    else:
        expected=[]
        for task in json.loads(manifest.read_text())["tasks"]:
            config=root/"configs"/Path(task["config"]).name
            cfg=json.loads(config.read_text())
            expected.append(dict(cfg,output=root/"confirmation"/Path(task["output"]).name))
    for case in expected:
        key={k:case[k] for k in ("method","target","width","seed")}
        path=case["output"]
        if path is None or not (path/"summary.json").exists():
            coverage.append(dict(key,status="unstarted"));continue
        summary=json.loads((path/"summary.json").read_text())
        status=summary["status"]
        verified=False
        if (path/"verification.json").exists() and (path/"artifacts.json").exists():
            verification=json.loads((path/"verification.json").read_text())
            artifacts=json.loads((path/"artifacts.json").read_text())
            verified=verification.get("verified",False) and verification.get("model") == artifacts.get("model")
        coverage.append(dict(key,status=status,verified=verified,optimizer_updates=summary["optimizer_updates"]))
        if not verified:continue
        row=dict(key,status=status,optimizer_updates=summary["optimizer_updates"],warmup_updates=summary["warmup_updates"],
            seconds=summary["optimizer_seconds"]+summary["warmup_seconds"],objective_evaluations=summary["objective_evaluations"],
            model_artifact=artifacts["model"],run_directory=str(path),**verification["selected"])
        if (path/"execution.json").exists():
            row["wall_seconds_including_artifacts_and_verification"]=sum(e["total_seconds"] for e in json.loads((path/"execution.json").read_text()))
        rows.append(row)
    return rows,coverage


def aggregate(rows,method,target,width,evaluation):
    cells=[r for r in rows if (r["method"],r["target"],r["width"]) == (method,target,width)]
    if len({r["seed"] for r in cells}) != len(cells):raise ValueError("Duplicate confirmation seed")
    metric=evaluation+"/report_l2re"
    values=np.array([r[metric] for r in cells])
    return values,dict(n=len(values),median=float(np.median(values)) if len(values) else None,
        minimum=float(values.min()) if len(values) else None,maximum=float(values.max()) if len(values) else None)


def draw(root,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter
    rows,coverage=collect(root)
    frozen=root/"frozen-recipes.json"
    provisional=frozen.exists() and json.loads(frozen.read_text()).get("status") == "provisional"
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"coverage.json",dict(expected=225,verified=len(rows),counts=dict(Counter(c["status"] for c in coverage)),cells=coverage))
    write_json(output/"verified-results.json",rows)
    if rows:
        with (output/"verified-results.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=sorted({k for r in rows for k in r}));writer.writeheader();writer.writerows(rows)
    references=[]
    reference_root=root/"references"
    if (reference_root/"verification.json").exists() and (reference_root/"artifacts.json").exists():
        verify=json.loads((reference_root/"verification.json").read_text())
        artifact=json.loads((reference_root/"artifacts.json").read_text())
        if verify.get("verified") and verify.get("artifact") == artifact.get("model"):
            references=json.loads((reference_root/"results.json").read_text())
    if not rows and not references:return []
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    figures=[];statistics=[]
    for evaluation in ("standard","stable"):
        for selection in ("median","best-of-three"):
            fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
            for ax,name in zip(axes,TARGETS):
                for method in METHODS:
                    complete_x=[];complete_y=[];lower=[];upper=[]
                    for width in WIDTHS:
                        values,stat=aggregate(rows,method,name,width,evaluation)
                        if selection == "median":statistics.append(dict(method=method,target=name,width=width,evaluation=evaluation,**stat))
                        if len(values):ax.scatter([width]*len(values),values,s=16,alpha=.6,color=COLORS[method],zorder=3)
                        if len(values) == 3:
                            complete_x.append(width);complete_y.append(stat["median"] if selection == "median" else stat["minimum"])
                            lower.append(stat["minimum"]);upper.append(stat["maximum"])
                    ax.plot(complete_x,complete_y,"o-",color=COLORS[method],label=LABELS[method],ms=4)
                    if selection == "median" and complete_x:ax.fill_between(complete_x,lower,upper,color=COLORS[method],alpha=.12)
                for method,color,label in (("explicit-qi","#333333","Explicit QI (FP64)"),("quills","#777777","QUILLS (FP64 LS reference)")):
                    ref=sorted((r for r in references if r["target"] == name and r["method"] == method and r["status"] == "complete"),key=lambda r:r["width"])
                    ax.plot([r["width"] for r in ref],[r["selected"][evaluation+"/report_l2re"] for r in ref],"s--",color=color,label=label,ms=4)
                ax.set(xscale="log",yscale="log",xlabel="Actual hidden neurons",title=TITLES[name])
                ax.set_xticks(WIDTHS,[str(w) for w in WIDTHS]);ax.grid(alpha=.2,which="major")
            axes[0].set_ylabel("Relative L² error on fixed report grid")
            handles,labels=axes[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,0),ncol=4,frameon=False,fontsize=9)
            title=("Median and range" if selection == "median" else "Best of three")+f" · {evaluation} evaluation · {len(rows)}/225 verified models"
            fig.suptitle("FP64 · "+("Provisional recipes · " if provisional else "")+title)
            fig.text(.5,.13,"Domain [-1, 1]. Lines require three seeds; dots are individual models. Report grid: 8192 quarter-cell points.",ha="center",fontsize=8)
            fig.tight_layout(rect=(0,.16,1,.93))
            stem=f"accuracy-vs-width-{evaluation}-{selection}"
            for ext in ("png","pdf"):fig.savefig(output/(stem+"."+ext),dpi=180,bbox_inches="tight")
            plt.close(fig);figures.append(stem)
        if not rows:continue
        limits=(min(r["seconds"] for r in rows)*.5,max(r["seconds"] for r in rows)*2)
        fig,axes=plt.subplots(1,3,figsize=(14,4.3),sharey=True)
        for ax,name in zip(axes,TARGETS):
            for method in METHODS:
                cells=[r for r in rows if r["target"] == name and r["method"] == method]
                ax.scatter([r["seconds"] for r in cells],[r[evaluation+"/report_l2re"] for r in cells],color=COLORS[method],s=24,alpha=.7,label=LABELS[method])
            ax.set(xscale="log",yscale="log",xlabel="Training seconds (including warmup)",title=TITLES[name]);ax.grid(alpha=.2)
            ax.set_xlim(*limits)
            ax.xaxis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_:f"{value:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            if not any(r["target"] == name for r in rows):
                ax.text(.5,.5,"No verified trained models yet",transform=ax.transAxes,ha="center",fontsize=9)
        axes[0].set_ylabel("Relative L² error on fixed report grid")
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False)
        fig.suptitle("FP64 · "+("Provisional recipes · " if provisional else "")+f"Accuracy versus measured training time · {evaluation} evaluation")
        fig.text(.5,.12,f"Domain [-1, 1]. Each dot is one width/seed combination; {len(rows)}/225 verified models. Report grid: 8192 quarter-cell points.",ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.16,1,.93))
        stem=f"accuracy-vs-time-{evaluation}"
        for ext in ("png","pdf"):fig.savefig(output/(stem+"."+ext),dpi=180,bbox_inches="tight")
        plt.close(fig);figures.append(stem)
    write_json(output/"seed-statistics.json",statistics)
    return figures


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();print(json.dumps(draw(args.root,args.output)))
