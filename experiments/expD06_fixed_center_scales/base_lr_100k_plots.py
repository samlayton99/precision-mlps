"""Figures from verified base-rate artifacts; no report generation."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
import numpy as np

from . import base_lr_100k as study
from .base_lr_100k_analysis import ROOT

TITLES = dict(runge="Runge",mixed="Mixed (1, 10)",five_sine="Five sines (1, 2, 4, 8, 16)")
LABELS = {"A":"A: readout h, centers √h","B":"B: readout h, centers 1",
          "C":"C: readout √h, centers √h","D":"D: readout √h, centers 1"}
RATE_COLORS = dict(zip(study.BASE_RATES,("#264653","#2a9d8f","#d79515","#e76f51","#8c4fb1")))
SETTING_COLORS = dict(zip(LABELS,("#1764ab","#dc8120","#288548","#9e5299")))
COMPARE_COLORS = ("#1764ab","#dc8120")


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=160)
    plt.close(fig)


def case_id(name,setting,seed,rate):
    return study.group_name(name,seed,rate,rate==.001 and setting=="A")+f"_{setting}"


def trajectory(records,name,setting,seed,rate):
    identity = case_id(name,setting,seed,rate)
    return sorted([r for r in records if r["run_id"]==identity and not r["failed_at"]],key=lambda r:r["step"])


def rate_legend():
    return [Line2D([],[],color=color,label=f"η₀={rate:g}") for rate,color in RATE_COLORS.items()]


def draw_phase(ax,rows,color,label):
    rows = [r for r in rows if r["step"]>=1000]
    if not rows:
        return
    xs = [r["refits"][1]["midpoint_mse"] for r in rows]
    ys = [r["executed_midpoint_mse"] for r in rows]
    ax.loglog(xs,ys,color=color,lw=.9,label=label)
    for i in range(1,len(rows)):
        ax.annotate("",xy=(xs[i],ys[i]),xytext=(xs[i-1],ys[i-1]),
                    arrowprops=dict(arrowstyle="->",color=color,lw=.5,mutation_scale=6))
    for age,marker in ((1000,"o"),(20000,"s"),(50000,"D"),(100000,"^")):
        for x,y,r in zip(xs,ys,rows):
            if r["step"]==age:
                ax.scatter(x,y,color=color,marker=marker,s=22,edgecolors="black",linewidths=.3,zorder=4)


def rate_response(paired,out):
    fig,axes = plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    for ax,name in zip(axes,study.TARGETS):
        for setting,color in SETTING_COLORS.items():
            rows = sorted([r for r in paired if r["target"]==name and r["setting"]==setting],key=lambda r:r["base_lr"])
            ax.loglog([r["base_lr"] for r in rows],[r["mean_window_100k"] if r["eligible"] else np.nan for r in rows],
                      color=color,marker="o",lw=1.5,label=LABELS[setting])
            for seed,marker in ((0,"."),(1,"x")):
                ax.scatter([r["base_lr"] for r in rows],[r[f"seed{seed}_window_100k"] for r in rows],
                           color=color,marker=marker,alpha=.45,s=24)
        ax.axvline(.001,color=".65",ls=":",lw=.8)
        ax.set(title=TITLES[name],xlabel="Constant base learning rate η₀",ylabel="Final 2k-update training MSE")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle("Base LR changes the comparison · Adam, W=512, slope factor 1/h\nLines: two-seed mean; faint dots/crosses: seeds 0/1; vertical line: previous base LR")
    save(fig,out,"rate_response")


def histories(arrays,selected,out):
    for tuned,filename in ((False,"all_histories"),(True,"selected_histories")):
        fig,axes = plt.subplots(3,4,figsize=(16,10.5),layout="constrained")
        for ir,name in enumerate(study.TARGETS):
            for ic,setting in enumerate(LABELS):
                ax = axes[ir,ic]
                best = next(r for r in selected if (r["target"],r["setting"])==(name,setting))
                pairs = list(RATE_COLORS.items()) if not tuned else [(best["base_lr"],COMPARE_COLORS[0])]
                if tuned and best["base_lr"]!=.001:
                    pairs.append((.001,COMPARE_COLORS[1]))
                for rate,color in pairs:
                    if rate is None:
                        continue
                    for seed,ls in ((0,"-"),(1,"--")):
                        curve = arrays[case_id(name,setting,seed,rate)+"_window"]
                        idx = np.unique(np.r_[np.arange(0,len(curve),100),len(curve)-1]).astype(int)
                        ax.semilogy((idx+2000)/1000,curve[idx],color=color,ls=ls,lw=1.1)
                label = f"\nbest η₀={best['base_lr']:g}" if tuned and best["eligible"] else ""
                ax.set_title(f"{TITLES[name]}\n{LABELS[setting]}{label}",fontsize=10)
                ax.set(xlabel="Updates (thousands)",ylabel="Trailing 2k-update training MSE")
                ax.axvline(20,color=".7",lw=.6,ls=":")
                ax.axvline(50,color=".7",lw=.6,ls=":")
                ax.grid(alpha=.12)
        handles = rate_legend() if not tuned else [Line2D([],[],color=c,label=l) for c,l in zip(COMPARE_COLORS,("Best tested LR for this setting","Previous η₀=0.001"))]
        handles += [Line2D([],[],color="k",ls=ls,label=f"Seed {s}") for s,ls in ((0,"-"),(1,"--"))]
        fig.legend(handles=handles,loc="outside upper center",ncol=len(handles),fontsize=9)
        save(fig,out,filename)


def phases(records,out,targets=study.TARGETS):
    for name in targets:
        fig,axes = plt.subplots(2,4,figsize=(17,8.5),layout="constrained")
        for seed in (0,1):
            for col,setting in enumerate(LABELS):
                ax = axes[seed,col]
                for rate,color in RATE_COLORS.items():
                    draw_phase(ax,trajectory(records,name,setting,seed,rate),color,f"η₀={rate:g}")
                lo = min(ax.get_xlim()[0],ax.get_ylim()[0]); hi=max(ax.get_xlim()[1],ax.get_ylim()[1])
                limits = ax.get_xlim(),ax.get_ylim()
                ax.plot([lo,hi],[lo,hi],color=".4",ls=":",lw=.8)
                ax.set(xlim=limits[0],ylim=limits[1],title=f"{LABELS[setting]} · seed {seed}",
                       xlabel="Detached-refit midpoint MSE",ylabel="Executed midpoint MSE")
                ax.xaxis.set_major_locator(LogLocator(base=10,numticks=5))
                ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        fig.legend(handles=rate_legend(),loc="outside lower center",ncol=5)
        fig.suptitle(f"{TITLES[name]}: executed/refit trajectories · arrows follow training\n1k ○ · 20k □ · 50k ◇ · 100k △; equal-error reference dotted when in view; refit cutoff 10⁻¹²",fontsize=12)
        save(fig,out,f"phase_{name}")


def geometry(arrays,selected,out,targets=study.TARGETS):
    h = 2/467
    for name in targets:
        fig,axes = plt.subplots(2,4,figsize=(17,8),layout="constrained")
        cdf,ca = plt.subplots(2,4,figsize=(17,8),layout="constrained")
        for col,setting in enumerate(LABELS):
            best = next(r for r in selected if (r["target"],r["setting"])==(name,setting))
            for row,rate in enumerate((.001,best["base_lr"])):
                if rate is None:
                    continue
                for seed,marker in ((0,"o"),(1,"^")):
                    stem = case_id(name,setting,seed,rate)+"_t100000"
                    if stem+"_gamma" not in arrays:
                        continue
                    lam = abs(h*arrays[stem+"_gamma"])
                    centers,activity = arrays[stem+"_centers"],arrays[stem+"_activity"]
                    weight = activity/activity.sum() if activity.sum() else np.zeros_like(activity)
                    axes[row,col].scatter(centers,lam,c=np.maximum(weight,1e-8),cmap="viridis",
                        norm=LogNorm(1e-8,.1),s=8,marker=marker,alpha=.55,rasterized=True)
                    order = np.argsort(lam)
                    for ls,values in (("-",np.arange(1,len(lam)+1)/len(lam)),("--",np.cumsum(weight[order]))):
                        ca[seed,col].plot(lam[order],values,color=COMPARE_COLORS[row],ls=ls,lw=1)
                prefix = "Previous" if row==0 else "Selected"
                axes[row,col].set(title=f"{LABELS[setting]}\n{prefix} η₀={rate:g}",xlabel="Learned center xⱼ",ylabel="|hγⱼ|")
                axes[row,col].set_yscale("symlog",linthresh=1e-3,linscale=.4)
                axes[row,col].set_ylim(bottom=0)
                for edge in (-1,1):
                    axes[row,col].axvline(edge,color=".6",lw=.6,ls=":")
            for seed in (0,1):
                ca[seed,col].set(title=f"{LABELS[setting]} · seed {seed}",xlabel="|hγⱼ|",ylabel="Cumulative fraction",ylim=(0,1.02))
                ca[seed,col].set_xscale("symlog",linthresh=1e-3,linscale=.4)
                ca[seed,col].set_xlim(left=0)
        fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(1e-8,.1),cmap="viridis"),ax=axes,shrink=.65,label="Contribution weight within each seed")
        fig.suptitle(f"{TITLES[name]}: learned geometry at 100k\nSeed 0 circles; seed 1 triangles; all neurons, including halos",fontsize=12)
        cdf.suptitle(f"{TITLES[name]}: 100k scale distributions\nBlue: previous η₀=0.001; orange: selected η₀; solid: neuron counts; dashed: contribution weights",fontsize=12)
        save(fig,out,f"geometry_{name}")
        save(cdf,out,f"cdf_{name}")


def frequency_histories(records,selected,out):
    for name in ("mixed","five_sine"):
        frequencies = study.prior.FREQUENCIES[name]
        fig,axes = plt.subplots(2,4,figsize=(17,8),layout="constrained")
        for col,setting in enumerate(LABELS):
            best = next(r for r in selected if (r["target"],r["setting"])==(name,setting))
            for seed in (0,1):
                ax = axes[seed,col]
                for rate,ls in ((.001,"--"),(best["base_lr"],"-")):
                    if rate is None:
                        continue
                    rows = trajectory(records,name,setting,seed,rate)
                    for i,freq in enumerate(frequencies):
                        ax.semilogy([r["step"]/1000 for r in rows],
                            [r["frequency_error"]["relative_amplitude_phase_error"][i] for r in rows],color=f"C{i}",ls=ls,lw=1.1)
                ax.set(title=f"{LABELS[setting]} · seed {seed}\nbest η₀={best['base_lr']}",xlabel="Updates (thousands)",ylabel="Relative sine/cosine coefficient error")
        handles = [Line2D([],[],color=f"C{i}",label=f"Frequency {freq}") for i,freq in enumerate(frequencies)]
        handles += [Line2D([],[],color="k",ls=ls,label=l) for ls,l in (("-","Selected base LR"),("--","Previous base LR"))]
        fig.legend(handles=handles,loc="outside upper center",ncol=len(handles),fontsize=9)
        save(fig,out,f"frequency_{name}")


def main():
    data = ROOT/"analysis"
    records = json.loads((data/"checkpoints.json").read_text())
    paired = json.loads((data/"paired_scores.json").read_text())
    selected = json.loads((data/"selected.json").read_text())
    arrays = {}
    for group in dict.fromkeys(r["group"] for r in study.manifest()):
        with np.load(data/f"{group}.npz") as archive:
            arrays.update(dict(archive))
    out = ROOT/"figures"
    out.mkdir(exist_ok=True)
    rate_response(paired,out)
    histories(arrays,selected,out)
    phases(records,out)
    geometry(arrays,selected,out)
    frequency_histories(records,selected,out)
    print("Wrote 14 figures",flush=True)


if __name__ == "__main__":
    main()
