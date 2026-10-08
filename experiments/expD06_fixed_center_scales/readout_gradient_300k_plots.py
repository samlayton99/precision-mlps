"""Target- and seed-resolved figures for the unchanged 100k-to-300k continuations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np

from . import readout_gradient_300k as study
from .readout_gradient_100k_plots import COLORS,LABELS,TITLES,save
from .readout_gradient_300k_analysis import AGES


def load(root,target):
    rows=[r for r in study.manifest() if r["target"]==target]
    records={};arrays={}
    for row in rows:
        path=root/"analysis"/row["group"]
        saved=json.loads(path.with_suffix(".json").read_text())
        records[row["seed"],row["rule"]]=sorted(saved["checkpoints"],key=lambda r:r["step"])
        with np.load(path.with_suffix(".npz")) as archive:
            arrays.update({k:archive[k] for k in archive.files})
    return rows,records,arrays


def legend():
    return [Line2D([],[],color=COLORS[r],label=LABELS[r]) for r in study.RULES]


def details(root,target,rows,records,arrays):
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout="constrained")
    for seed in (0,1):
        phase,history,cdf=axes[seed]
        for rule in study.RULES:
            row=next(r for r in rows if (r["seed"],r["rule"])==(seed,rule));rid=row["run_id"]
            points=records[seed,rule];late=[r for r in points if r["step"]>=study.START]
            color=COLORS[rule]
            phase.loglog([r["refits"][1]["midpoint_mse"] for r in late],
                         [r["executed_midpoint_mse"] for r in late],color=color,lw=1)
            for age,marker in zip(AGES,("o","^","s","D","*")):
                r=next((r for r in late if r["step"]==age),None)
                if r:phase.scatter(r["refits"][1]["midpoint_mse"],r["executed_midpoint_mse"],color=color,marker=marker,s=42)
            window=arrays[rid+"_window"];idx=np.unique(np.r_[np.arange(0,len(window),200),len(window)-1]).astype(int)
            history.semilogy((idx+2000)/1000,window[idx],color=color,lw=1)
            history.semilogy([r["step"]/1000 for r in points if r["step"]],
                [r["refits"][1]["midpoint_mse"] for r in points if r["step"]],color=color,ls=":",lw=1)
            stem=f"{rid}_t300000"
            if stem+"_gamma" in arrays:
                lam=abs((2/467)*arrays[stem+"_gamma"]);weight=arrays[stem+"_activity"];order=np.argsort(lam)
                cdf.plot(lam[order],np.arange(1,513)/512,color=color)
                cdf.plot(lam[order],np.cumsum(weight[order])/weight.sum(),color=color,ls=":")
        phase.set(xlabel="Detached refit MSE R",ylabel="Executed checkpoint MSE E",title=f"Seed {seed} · 100k–300k phase path")
        xlim,ylim=phase.get_xlim(),phase.get_ylim();lo=max(xlim[0],ylim[0]);hi=min(xlim[1],ylim[1])
        if lo<hi:phase.plot([lo,hi],[lo,hi],ls="--",color=".5",lw=.8)
        phase.set(xlim=xlim,ylim=ylim)
        history.axvline(100,color=".6",ls="--",lw=.8)
        history.set(xlabel="Updates (thousands)",ylabel="MSE",title="Full history · solid 2k window / dotted refit")
        cdf.set(xlabel="|hγ|",ylabel="Cumulative fraction",title="300k · solid count / dotted activity",ylim=(0,1.02))
        cdf.set_xscale("symlog",linthresh=1e-4);cdf.set_xlim(left=0)
        for ax in axes[seed]:ax.grid(alpha=.15)
    fig.suptitle(f"{TITLES[target]} · same rules and constant rates through 300k\nPhase markers: 100k circle · 150k triangle · 200k square · 250k diamond · 300k star; dashed diagonal E = R")
    fig.legend(handles=legend(),loc="outside lower center",ncol=4)
    save(fig,root/"figures",f"trajectories_{target}")


def separation(root,target,records):
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout="constrained")
    for seed in (0,1):
        baseline={r["step"]:r for r in records[seed,"ordinary"] if r["step"]>=study.START}
        for rule in study.RULES:
            points=[r for r in records[seed,rule] if r["step"] in baseline]
            ages=[r["step"]/1000 for r in points];color=COLORS[rule]
            if rule!="ordinary":
                axes[seed,0].semilogy(ages,[baseline[r["step"]]["window_train_mse"]/r["window_train_mse"] for r in points],color=color)
                ratios=np.array([[a["midpoint_mse"]/b["midpoint_mse"] for a,b in zip(baseline[r["step"]]["refits"],r["refits"])] for r in points])
                axes[seed,1].semilogy(ages,ratios[:,1],color=color)
                axes[seed,1].fill_between(ages,ratios.min(axis=1),ratios.max(axis=1),color=color,alpha=.12)
            axes[seed,2].plot(ages,[r["lambda_quantiles"][2] for r in points],color=color)
            axes[seed,2].plot(ages,[r["activity_weighted_lambda_quantiles"][1] for r in points],color=color,ls=":")
        for ax in axes[seed,:2]:ax.axhline(1,color=".5",ls="--",lw=.8)
        axes[seed,0].set(ylabel="Ordinary / method",title=f"Seed {seed} · training-window advantage")
        axes[seed,1].set(ylabel="Ordinary / method",title="Refit advantage · band spans SVD cutoffs")
        axes[seed,2].set(ylabel="Median |hγ|",title="Solid count / dotted activity")
        for ax in axes[seed]:ax.set_xlabel("Updates (thousands)");ax.grid(alpha=.15)
    fig.suptitle(f"{TITLES[target]} · does separation persist, widen or close?\nRatios above 1 favor the modified method; bands show cutoff sensitivity, not statistical uncertainty")
    fig.legend(handles=legend(),loc="outside lower center",ncol=4)
    save(fig,root/"figures",f"separation_{target}")


def geometry(root,target,seed,rows,arrays):
    fig,axes=plt.subplots(4,4,figsize=(16,12),sharex=True,sharey=True,layout="constrained")
    for i,rule in enumerate(study.RULES):
        row=next(r for r in rows if (r["seed"],r["rule"])==(seed,rule))
        for j,age in enumerate((100000,150000,200000,300000)):
            stem=f"{row['run_id']}_t{age}";ax=axes[i,j]
            if stem+"_gamma" not in arrays:continue
            gamma,centers,activity=[arrays[stem+"_"+k] for k in ("gamma","centers","activity")]
            sc=ax.scatter(centers,abs((2/467)*gamma),c=np.maximum(activity/activity.sum(),1e-8),s=8,
                norm=LogNorm(1e-8,.1),cmap="viridis",alpha=.8)
            ax.axvline(-1,color=".6",ls=":",lw=.7);ax.axvline(1,color=".6",ls=":",lw=.7)
            ax.set_yscale("symlog",linthresh=1e-4)
            ax.set(title=f"{LABELS[rule]} · {age//1000}k",xlabel="Center xⱼ")
            if j==0:ax.set_ylabel("|hγⱼ|")
    fig.colorbar(sc,ax=axes.ravel().tolist(),shrink=.6,label="Normalized |c| × std(tanh feature)")
    fig.suptitle(f"{TITLES[target]} · seed {seed} · all 512 neurons and common axes")
    save(fig,root/"figures",f"geometry_{target}_s{seed}")


def frequency(root,target,seed,rows,records,arrays):
    fig,axes=plt.subplots(4,2,figsize=(13,12),layout="constrained")
    frequencies=study.prior.data.FREQUENCIES[target];colors=plt.cm.viridis(np.linspace(.05,.9,len(frequencies)))
    for i,rule in enumerate(study.RULES):
        row=next(r for r in rows if (r["seed"],r["rule"])==(seed,rule))
        points=[r for r in records[seed,rule] if r["step"]>=study.START];stem=f"{row['run_id']}_t300000"
        for k,(freq,color) in enumerate(zip(frequencies,colors)):
            axes[i,0].semilogy([r["step"]/1000 for r in points],[r["frequency_error"]["relative_amplitude_phase_error"][k] for r in points],color=color)
            axes[i,0].semilogy([r["step"]/1000 for r in points],[r["refits"][1]["frequency_error"]["relative_amplitude_phase_error"][k] for r in points],color=color,ls=":")
            if stem+"_gamma" in arrays:
                lam=abs((2/467)*arrays[stem+"_gamma"]);contribution=arrays[stem+"_mode_contributions"]
                weight=np.hypot(contribution[k],contribution[k+len(frequencies)]);order=np.argsort(lam)
                axes[i,1].plot(lam[order],np.cumsum(weight[order])/weight.sum(),color=color,label=f"k={freq}")
        axes[i,0].set(title=LABELS[rule],xlabel="Updates (thousands)",ylabel="Relative frequency-pair error")
        axes[i,1].set(xlabel="|hγ|",ylabel="Cumulative contribution magnitude",ylim=(0,1.02))
        axes[i,1].set_xscale("symlog",linthresh=1e-4);axes[i,1].set_xlim(left=0)
        for ax in axes[i]:ax.grid(alpha=.15)
    axes[0,1].legend(ncol=5,fontsize=8)
    fig.suptitle(f"{TITLES[target]} · seed {seed}\nLeft: solid executed / dotted refit; right: 300k contributions before cancellation")
    save(fig,root/"figures",f"frequency_{target}_s{seed}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=study.ROOT)
    p.add_argument("--target",choices=study.TARGETS);args=p.parse_args()
    for target in (args.target,) if args.target else study.TARGETS:
        rows,records,arrays=load(args.root,target)
        details(args.root,target,rows,records,arrays);separation(args.root,target,records)
        for seed in (0,1):geometry(args.root,target,seed,rows,arrays);frequency(args.root,target,seed,rows,records,arrays)
