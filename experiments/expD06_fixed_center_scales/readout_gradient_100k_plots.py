"""Rate sensitivities and trajectory diagnostics for independently trained rules."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np

from . import readout_gradient_100k as study
from .readout_gradient_100k_analysis import rows_for_root
from .function_sweep_100k_plots import TITLES, save as save_figure

RULES = study.kernel.RULES
LABELS = dict(ordinary="Ordinary",hard_pre="Hard sign, pre",soft_pre="Soft sign, pre",
              soft_post="Soft sign, post",frozen_pre="Initial gain, pre",frozen_post="Initial gain, post")
COLORS = dict(zip(RULES,("#1764ab","#d1495b","#188568","#8551a8","#ad7418","#1598aa")))
AGES=(1000,20000,50000,100000)


def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    save_figure(fig,out,name)


def legend():
    return [Line2D([],[],color=COLORS[r],label=LABELS[r]) for r in RULES]


def load(root,name,cell=None,seed=None):
    selection=json.loads((root/"selection.json").read_text())["selected"] if cell is None else None
    rows=[r for r in rows_for_root(root) if r["target"]==name and
          (seed is None or r["seed"]==seed) and
          r["rate_cell"]==(cell if cell else selection[r["rule"]])]
    assert len(rows)==(12 if seed is None else 6)
    records,endpoints,arrays=[],[],{}
    for row in rows:
        path=root/"analysis"/row["group"]
        saved=json.loads(path.with_suffix(".json").read_text())
        records.extend(r for r in saved["checkpoints"] if r["run_id"]==row["run_id"])
        endpoints.extend(r for r in saved["endpoints"] if r["run_id"]==row["run_id"])
        with np.load(path.with_suffix(".npz")) as archive:
            arrays.update({k:archive[k] for k in archive.files if k.startswith(row["run_id"]+"_")})
    return rows,records,endpoints,arrays


def identity(rows,rule,seed):
    return next(r for r in rows if (r["rule"],r["seed"])==(rule,seed))


def rate_maps(root):
    endpoints=[];terminal=[]
    for group in dict.fromkeys(r["group"] for r in study.manifest()):
        saved=json.loads((root/"analysis"/f"{group}.json").read_text())
        endpoints.extend(saved["endpoints"])
        terminal.extend(r for r in saved["checkpoints"] if r["step"]==100000)
    for metric in ("window","refit"):
        fig,axes=plt.subplots(2,2,figsize=(13,8.5),layout="constrained")
        values={}
        for r in endpoints if metric=="window" else terminal:
            value=(r["window_100k"] if metric=="window" else r["refits"][1]["midpoint_mse"]) if not r["failed_at"] else np.nan
            values[r["target"],r["seed"],r["setting"],r["prescription"]]=value
        finite=[v for v in values.values() if v is not None and np.isfinite(v) and v>0]
        norm=LogNorm(min(finite),max(finite))
        for ax,(name,seed) in zip(axes.flat,((n,s) for n in study.DISCOVERY for s in (0,1))):
            matrix=np.array([[values[name,seed,rule,c[0]] for c in study.RATE_CELLS] for rule in RULES],float)
            im=ax.imshow(matrix,norm=norm,cmap="viridis_r",aspect="auto")
            for i in range(6):
                for j in range(6):
                    v=matrix[i,j]
                    ax.text(j,i,f"{v:.1e}" if np.isfinite(v) else "failed",ha="center",va="center",fontsize=8,
                            color="white" if np.isfinite(v) and norm(v)>.5 else "black")
            ax.set(xticks=range(6),xticklabels=[c[0] for c in study.RATE_CELLS],
                   yticks=range(6),yticklabels=[LABELS[r] for r in RULES],title=f"{TITLES[name]} · seed {seed}")
            ax.tick_params(axis="x",labelrotation=25)
        label="Trailing 2k training MSE" if metric=="window" else "Detached refit MSE · cutoff 10⁻¹²"
        fig.colorbar(im,ax=axes.ravel().tolist(),label=label,shrink=.8)
        fig.suptitle(f"100k rate ablation · {label} · smaller is better")
        save(fig,root/"figures",f"rates_{metric}")


def details(root,name,cell=None):
    rows,records,_,arrays=load(root,name,cell)
    tag=cell or "selected"
    fig,axes=plt.subplots(2,4,figsize=(19,8.5),layout="constrained")
    for seed in (0,1):
        phase,history,cdf,scale=axes[seed]
        for rule in RULES:
            row=identity(rows,rule,seed);rid=row["run_id"]
            points=sorted([r for r in records if r["run_id"]==rid and not r["failed_at"]],key=lambda r:r["step"])
            points=[r for r in points if r["step"]>0]
            color=COLORS[rule]
            xx=[r["refits"][1]["midpoint_mse"] for r in points];yy=[r["executed_midpoint_mse"] for r in points]
            phase.loglog(xx,yy,color=color,lw=.9,alpha=.8)
            for age,marker in zip(AGES,("o","s","D","^")):
                found=next((i for i,r in enumerate(points) if r["step"]==age),None)
                if found is not None:phase.scatter(xx[found],yy[found],color=color,marker=marker,s=24,zorder=3)
            window=arrays[rid+"_window"];idx=np.unique(np.r_[np.arange(0,len(window),200),len(window)-1]).astype(int)
            history.semilogy((idx+2000)/1000,window[idx],color=color,lw=1)
            history.semilogy([r["step"]/1000 for r in points],xx,color=color,ls=":",lw=1)
            last=next((r for r in points if r["step"]==100000),None)
            if last:
                stem=f"{rid}_t100000";lam=abs(study.data.core.geometry(467).h*arrays[stem+"_gamma"])
                activity=arrays[stem+"_activity"];order=np.argsort(lam)
                cdf.plot(lam[order],np.arange(1,len(lam)+1)/len(lam),color=color,lw=1)
                cdf.plot(lam[order],np.cumsum(activity[order])/activity.sum(),color=color,ls=":",lw=1)
            scale.plot([r["step"]/1000 for r in points],[r["lambda_quantiles"][2] for r in points],color=color,lw=1)
            scale.plot([r["step"]/1000 for r in points],[r["activity_weighted_lambda_quantiles"][1] for r in points],color=color,ls=":",lw=1)
        phase.set(xlabel="Detached refit MSE R",ylabel="Executed MSE E",title=f"Seed {seed} · phase trajectory")
        xlim,ylim=phase.get_xlim(),phase.get_ylim()
        diagonal=(max(xlim[0],ylim[0]),min(xlim[1],ylim[1]))
        if diagonal[0]<diagonal[1]:
            phase.plot(diagonal,diagonal,color=".6",ls="--",lw=.7,zorder=0)
            phase.text(diagonal[1],diagonal[1],"E = R",color=".5",fontsize=8,ha="right",va="bottom")
        phase.set(xlim=xlim,ylim=ylim)
        history.set(xlabel="Updates (thousands)",ylabel="MSE",title="Solid: 2k window · dotted: refit")
        cdf.set(xlabel="|hγ|",ylabel="Cumulative fraction",title="Final CDF · solid: count · dotted: activity")
        cdf.set_xscale("symlog",linthresh=1e-4)
        cdf.set(xlim=(0,None),ylim=(0,1.02))
        scale.set(xlabel="Updates (thousands)",ylabel="Median |hγ|",title="Solid: count · dotted: activity")
        scale.set_yscale("symlog",linthresh=1e-4)
        for ax in axes[seed]:ax.grid(alpha=.12)
    subtitle=(f"Common rate cell {cell}" if cell else "One discovery-selected rate cell per rule")
    fig.suptitle(f"{TITLES[name]} · {subtitle}\nMarkers: 1k circle · 20k square · 50k diamond · 100k triangle")
    fig.legend(handles=legend(),loc="outside lower center",ncol=3)
    save(fig,root/"figures",f"details_{name}_{tag}")


def geometry(root,name,seed,cell=None):
    rows,_,_,arrays=load(root,name,cell,seed);tag=cell or "selected";h=2/467
    fig,axes=plt.subplots(6,4,figsize=(16,17),sharex=True,sharey=True,layout="constrained")
    for i,rule in enumerate(RULES):
        row=identity(rows,rule,seed)
        for j,age in enumerate(AGES):
            ax=axes[i,j];stem=f"{row['run_id']}_t{age}"
            if stem+"_gamma" not in arrays:continue
            gamma,centers,activity=[arrays[stem+"_"+k] for k in ("gamma","centers","activity")]
            for sign,marker in ((True,"o"),(False,"x")):
                mask=(gamma>=0)==sign
                color=np.maximum(activity[mask]/activity.sum(),1e-8)
                sc=ax.scatter(centers[mask],abs(h*gamma[mask]),c=color,s=7,marker=marker,
                              cmap="viridis",norm=LogNorm(1e-8,.1),alpha=.75)
            ax.axvline(-1,color=".7",ls=":",lw=.7);ax.axvline(1,color=".7",ls=":",lw=.7)
            ax.set_yscale("symlog",linthresh=1e-4)
            ax.set(title=f"{LABELS[rule]} · {row['rate_cell']} · {age//1000}k",xlabel="Center xⱼ")
            if j==0:ax.set_ylabel("|hγⱼ|")
    fig.colorbar(sc,ax=axes.ravel().tolist(),shrink=.5,label="Normalized |c| × std(tanh feature)")
    fig.suptitle(f"{TITLES[name]} · seed {seed} · {tag}\nAll 512 neurons · circle: nonnegative γ · cross: negative γ · common axes")
    save(fig,root/"figures",f"geometry_{name}_{tag}_s{seed}")


def signals(root,name):
    rows,_,_,arrays=load(root,name)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for seed in (0,1):
        for rule in RULES:
            row=identity(rows,rule,seed);rid=row["run_id"]
            ages=arrays[rid+"_trace_ages"]/1000;trace=arrays[rid+"_trace_sample"]
            for ax,col in zip(axes[seed],(15,16,9)):
                ax.plot(ages,trace[:,col],color=COLORS[rule],lw=.9)
        for j,ax in enumerate(axes[seed]):
            if j<2:ax.set_yscale("log")
            ax.set(xlabel="Updates (thousands)",title=f"Seed {seed} · "+("Factor-free slope signal RMS","Slope moment-input RMS","Slope epsilon-dominated fraction")[j])
            ax.grid(alpha=.15)
    fig.suptitle(f"{TITLES[name]} · independently selected rate cells · sampled per-update diagnostics")
    fig.legend(handles=legend(),loc="outside lower center",ncol=3)
    save(fig,root/"figures",f"signals_{name}")


def residuals(root,name,seed):
    rows,_,_,arrays=load(root,name,seed=seed)
    fig,axes=plt.subplots(6,3,figsize=(15,15),sharex=True,sharey="row",layout="constrained")
    xx=-1+(np.arange(32768)+.5)*2/32768
    for i,rule in enumerate(RULES):
        row=identity(rows,rule,seed)
        for j,age in enumerate((20000,50000,100000)):
            ax=axes[i,j];stem=f"{row['run_id']}_t{age}"
            for key,color in (("executed_residual","#1764ab"),("refit_residual","#d87816")):
                if stem+"_"+key in arrays:ax.semilogy(xx,np.maximum(abs(arrays[stem+"_"+key]),1e-16),color=color,lw=.65)
            ax.set(title=f"{LABELS[rule]} · {row['rate_cell']} · {age//1000}k",xlabel="x")
            if j==0:ax.set_ylabel("Absolute residual")
            ax.grid(alpha=.12)
    fig.suptitle(f"{TITLES[name]} · seed {seed} · selected rate cells\nBlue: executed · orange: detached refit at 10⁻¹² · common vertical scale within each row\nResiduals below 10⁻¹⁶ are displayed at 10⁻¹⁶; reported MSE is unclipped")
    save(fig,root/"figures",f"residual_{name}_s{seed}")


def frequency(root,name,seed):
    rows,records,_,arrays=load(root,name,seed=seed);frequencies=study.data.FREQUENCIES[name]
    fig,axes=plt.subplots(6,2,figsize=(13,16),layout="constrained")
    colors=plt.cm.viridis(np.linspace(.05,.9,len(frequencies)))
    for i,rule in enumerate(RULES):
        row=identity(rows,rule,seed);rid=row["run_id"]
        points=sorted([r for r in records if r["run_id"]==rid and r["step"] and not r["failed_at"]],key=lambda r:r["step"])
        last=next((r for r in points if r["step"]==100000),None)
        for k,(freq,color) in enumerate(zip(frequencies,colors)):
            axes[i,0].semilogy([r["step"]/1000 for r in points],[r["frequency_error"]["relative_amplitude_phase_error"][k] for r in points],color=color,lw=1)
            axes[i,0].semilogy([r["step"]/1000 for r in points],[r["refits"][1]["frequency_error"]["relative_amplitude_phase_error"][k] for r in points],color=color,ls=":",lw=1)
            if last:
                stem=f"{rid}_t100000";lam=abs((2/467)*arrays[stem+"_gamma"])
                contribution=arrays[stem+"_mode_contributions"]
                weight=np.hypot(contribution[k],contribution[k+len(frequencies)])
                order=np.argsort(lam);axes[i,1].plot(lam[order],np.cumsum(weight[order])/weight.sum(),color=color,label=f"k={freq}")
        axes[i,0].set(title=f"{LABELS[rule]} · {row['rate_cell']}",xlabel="Updates (thousands)",ylabel="Relative frequency-pair error")
        axes[i,1].set(xlabel="|hγ|",ylabel="Cumulative contribution magnitude")
        axes[i,1].set_xscale("symlog",linthresh=1e-4)
        axes[i,1].set(xlim=(0,None),ylim=(0,1.02))
        for ax in axes[i]:ax.grid(alpha=.12)
    axes[0,1].legend(ncol=len(frequencies),fontsize=8)
    fig.suptitle(f"{TITLES[name]} · seed {seed} · selected rate cells\nLeft: solid executed, dotted refit · right: final contributions before cancellation")
    save(fig,root/"figures",f"frequency_{name}_s{seed}")


def selected_target(root,name):
    details(root,name)
    signals(root,name)
    for seed in (0,1):
        geometry(root,name,seed)
        (frequency if name in study.data.FREQUENCIES else residuals)(root,name,seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=study.ROOT)
    p.add_argument("--target")
    p.add_argument("--cell")
    args=p.parse_args()
    if args.target:
        details(args.root,args.target,args.cell) if args.cell else selected_target(args.root,args.target)
    else:
        rate_maps(args.root)
        for name in study.DISCOVERY:
            for cell,*_ in study.RATE_CELLS:details(args.root,name,cell)
            for seed in (0,1):geometry(args.root,name,seed,"R0")
        for name in study.DISCOVERY+study.TRANSFER:selected_target(args.root,name)
