"""Plot the measured 100k evidence; all report prose is authored separately."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np

from . import phase_space_100k as study
from .phase_space_100k_analysis import ROOT, DISTRIBUTION_STEPS, key

COLORS = ("#1764ab", "#d97910")
LABELS = ("slope factor 1/h", "slope factor 1/h²")
TITLES = dict(runge="Runge", mixed="Mixed (1, 10)", three_sine="Three sines (1, 4, 16)",
              five_sine="Five sines (1, 2, 4, 8, 16)")
H = 2/467


def save(fig, output, name):
    fig.savefig(output/name,dpi=155)
    plt.close(fig)


def trajectory(records,name,arm,seed):
    return sorted([r for r in records if (r["target"],r["prescription"],r["seed"]) == (name,arm,seed)
                   and not r["failed_at"]],key=lambda r:r["step"])


def histories(records,arrays,output):
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,name in zip(axes.flat,study.TARGETS):
        for arm,color,label in zip(study.ARMS,COLORS,LABELS):
            for seed,ls in ((0,"-"),(1,"--")):
                curve = arrays[f"{name}_{arm}_s{seed}_window"]
                idx = np.unique(np.r_[np.arange(0,len(curve),100),len(curve)-1])
                ax.semilogy((idx+2000)/1000,curve[idx],color=color,ls=ls,lw=1.3,label=f"{label}, seed {seed}")
        ax.axvline(20,color=".5",ls=":",lw=.8)
        ax.axvline(50,color=".7",ls=":",lw=.8)
        ax.set(title=TITLES[name],xlabel="Updates (thousands)",ylabel="Trailing 2k-update training MSE")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Accuracy under continued joint Adam training\nW=512 · readout factor h · center factor √h · constant physical rates")
    save(fig,output,"window_errors.png")

    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,name in zip(axes.flat,study.TARGETS):
        for arm,color in zip(study.ARMS,COLORS):
            for seed,marker in ((0,"o"),(1,"s")):
                rows = trajectory(records,name,arm,seed)
                ts = [r["step"]/1000 for r in rows]
                ax.semilogy(ts,[r["executed_midpoint_mse"] for r in rows],color=color,marker=marker,ms=3,lw=1)
                ax.semilogy(ts,[r["refits"][1]["midpoint_mse"] for r in rows],color=color,marker=marker,ms=3,ls="--",lw=1)
        ax.axvline(20,color=".5",ls=":",lw=.8)
        ax.set(title=TITLES[name],xlabel="Updates (thousands)",ylabel="Midpoint MSE")
    handles = [Line2D([],[],color=c,label=l) for c,l in zip(COLORS,LABELS)]
    handles += [Line2D([],[],color="k",ls=ls,label=l) for ls,l in (("-","Executed"),("--","Detached refit"))]
    handles += [Line2D([],[],color="k",marker=m,ls="",label=f"Seed {s}") for s,m in ((0,"o"),(1,"s"))]
    axes[0,0].legend(handles=handles,fontsize=8,ncol=2)
    fig.suptitle("Executed and detached-refit errors at saved checkpoints\nPrimary relative SVD cutoff 10⁻¹²; all three cutoffs are retained in the evidence")
    save(fig,output,"refit_histories.png")


def phases(records,output):
    for names,filename in ((study.TARGETS[:2],"phase_runge_mixed.png"),(study.TARGETS[2:],"phase_sines.png")):
        fig,axes = plt.subplots(2,2,figsize=(12,9),layout="constrained")
        for row,seed in enumerate((0,1)):
            for col,name in enumerate(names):
                ax = axes[row,col]
                allx,ally = [],[]
                for arm,color,label in zip(study.ARMS,COLORS,LABELS):
                    rows = [r for r in trajectory(records,name,arm,seed) if r["step"] >= 1000]
                    if not rows:
                        continue
                    xs = [r["refits"][1]["midpoint_mse"] for r in rows]
                    ys = [r["executed_midpoint_mse"] for r in rows]
                    allx.extend(xs); ally.extend(ys)
                    ax.loglog(xs,ys,color=color,marker=".",ms=4,lw=1.1,label=label)
                    for i in range(1,len(rows)):
                        ax.annotate("",xy=(xs[i],ys[i]),xytext=(xs[i-1],ys[i-1]),
                                    arrowprops=dict(arrowstyle="->",color=color,lw=.6,mutation_scale=7))
                    for step,marker in ((1000,"o"),(20000,"s"),(50000,"D"),(100000,"^")):
                        r = next((r for r in rows if r["step"] == step), None)
                        if r is None:
                            continue
                        xx,yy = r["refits"][1]["midpoint_mse"],r["executed_midpoint_mse"]
                        ax.scatter(xx,yy,color=color,marker=marker,s=38,zorder=4,edgecolors="black",linewidths=.4)
                        offset = {1000:(-14,8),20000:(10,16),50000:(10,-2),100000:(10,-20)}[step]
                        if name == "runge" and arm == "h_inv_h" and step == 20000:
                            offset = (12,-8)
                        ax.annotate(f"{step//1000}k",(xx,yy),xytext=offset,textcoords="offset points",fontsize=8,color=color,
                                    arrowprops=dict(arrowstyle="-",color=color,lw=.45))
                if not allx:
                    ax.set_title(f"{TITLES[name]} · seed {seed}: no finite saved points")
                    continue
                lo,hi = min(allx+ally)/2,max(allx+ally)*2
                ax.plot([lo,hi],[lo,hi],"k:",lw=.8)
                ax.set(xlim=(min(allx)/3,max(allx)*3),ylim=(min(ally)/8,max(ally)*3),
                       xlabel="Detached-refit midpoint MSE",ylabel="Executed midpoint MSE",title=f"{TITLES[name]} · seed {seed}")
                ax.legend(fontsize=8)
        fig.suptitle("Executed/refit phase space: arrows follow training time\n1k ○ · 20k □ (continuation boundary for old targets) · 50k ◇ · 100k △; dotted line: equal error")
        save(fig,output,filename)


def distributions(arrays,output):
    for name in study.TARGETS:
        fig,axes = plt.subplots(4,2,figsize=(11,13),layout="constrained",sharex="col",sharey="col")
        cdf,ca = plt.subplots(2,2,figsize=(11,8),layout="constrained",sharex="col",sharey=True)
        for col,arm in enumerate(study.ARMS):
            for row,step in enumerate(DISTRIBUTION_STEPS):
                ax = axes[row,col]
                for seed,marker in ((0,"o"),(1,"^")):
                    stem = key(name,arm,seed,step)
                    if stem+"_gamma" not in arrays:
                        continue
                    lam = abs(H*arrays[stem+"_gamma"])
                    weight = arrays[stem+"_activity"]; weight = weight/weight.sum()
                    points = ax.scatter(arrays[stem+"_centers"],lam,c=np.maximum(weight,1e-8),
                        norm=LogNorm(1e-8,.1),cmap="viridis",s=9,marker=marker,alpha=.65,rasterized=True)
                    order = np.argsort(lam)
                    ca[seed,col].plot(lam[order],np.arange(1,len(lam)+1)/len(lam),color=f"C{row}",label=f"{step//1000}k")
                    ca[seed,col].plot(lam[order],np.cumsum(weight[order]),color=f"C{row}",ls="--")
                ax.set_yscale("symlog",linthresh=1e-3,linscale=.4)
                ax.set(title=f"{LABELS[col]} · {step//1000}k",ylabel="|hγⱼ|")
                ax.axvline(-1,color=".6",ls=":",lw=.8); ax.axvline(1,color=".6",ls=":",lw=.8)
            axes[-1,col].set_xlabel("Learned center xⱼ")
            axes[-1,col].set_ylim(bottom=max(0.,axes[-1,col].get_ylim()[0]))
            for seed in (0,1):
                ca[seed,col].set_xscale("symlog",linthresh=1e-3,linscale=.4)
                ca[seed,col].set_xlim(left=max(0.,ca[seed,col].get_xlim()[0]))
                ca[seed,col].set(ylim=(0,1.02),title=f"{LABELS[col]} · seed {seed}",xlabel="|hγⱼ|",ylabel="Cumulative fraction")
                ca[seed,col].legend(fontsize=8)
        fig.colorbar(points,ax=axes,label="Centered-contribution RMS / sum within each seed",shrink=.65)
        fig.suptitle(f"{TITLES[name]}: center and slope distributions\nSeed 0: circles · seed 1: triangles · logarithmic scale above 0.001, linear below")
        cdf.suptitle(f"{TITLES[name]}: scale distributions through training\nSolid: counts · dashed: contribution RMS weights · seeds shown separately · linear axis below 0.001")
        save(fig,output,f"geometry_{name}.png")
        save(cdf,output,f"cdf_{name}.png")

    fig,axes = plt.subplots(2,4,figsize=(16,7),layout="constrained")
    gaps,ga = plt.subplots(2,4,figsize=(16,7),layout="constrained")
    for col,name in enumerate(study.TARGETS):
        for row,arm in enumerate(study.ARMS):
            for seed in (0,1):
                steps = [s for s in study.REFIT_STEPS if s >= 1000 and key(name,arm,seed,s)+"_gamma" in arrays]
                values = np.array([abs(H*arrays[key(name,arm,seed,s)+"_gamma"]) for s in steps])
                axes[row,col].plot(np.array(steps)/1000,values,color=COLORS[seed],alpha=.055,lw=.6)
            axes[row,col].set_yscale("symlog",linthresh=1e-3,linscale=.4)
            axes[row,col].set_ylim(bottom=max(0.,axes[row,col].get_ylim()[0]))
            axes[row,col].set(title=f"{TITLES[name]}\n{LABELS[row]}",xlabel="Updates (thousands)",ylabel="Individual |hγⱼ|")
            axes[row,col].axvline(20,color="k",ls=":",lw=.7)
            for i,step in enumerate(DISTRIBUTION_STEPS):
                pairs = [np.diff(np.sort(arrays[key(name,arm,seed,step)+"_centers"]))/H for seed in (0,1)
                         if key(name,arm,seed,step)+"_centers" in arrays]
                if not pairs:
                    continue
                values = np.concatenate(pairs)
                ga[row,col].plot(np.sort(values),np.arange(1,len(values)+1)/len(values),color=f"C{i}",label=f"{step//1000}k")
            ga[row,col].set(xscale="symlog",xlim=(0,None),ylim=(0,1.02),title=f"{TITLES[name]}\n{LABELS[row]}",
                           xlabel="Sorted neighbor gap / h",ylabel="Cumulative fraction")
    fig.suptitle("Individual neurons retain their identity along each line\nAll 512 neurons per seed; seed 0 blue, seed 1 orange; faint lines can overlap")
    gaps.suptitle("Spatial coverage changes: sorted gaps between learned centers\nBoth seeds pooled equally; gaps include halo neurons")
    ga[0,0].legend(fontsize=8)
    save(fig,output,"neuron_motion.png")
    save(gaps,output,"center_gaps.png")


def frequencies(records,arrays,output):
    for name,frequencies in study.FREQUENCIES.items():
        errors,ea = plt.subplots(2,2,figsize=(12,8),layout="constrained")
        fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained",sharey="row")
        for row,arm in enumerate(study.ARMS):
            for seed in (0,1):
                rows = trajectory(records,name,arm,seed)
                for k,freq in enumerate(frequencies):
                    ea[row,seed].semilogy([r["step"]/1000 for r in rows],
                        [r["frequency_error"]["relative_amplitude_phase_error"][k] for r in rows],color=f"C{k}",lw=1.2)
                    ea[row,seed].semilogy([r["step"]/1000 for r in rows],
                        [r["refits"][1]["frequency_error"]["relative_amplitude_phase_error"][k] for r in rows],color=f"C{k}",ls="--",lw=1)
                ea[row,seed].set(title=f"{LABELS[row]} · seed {seed}",xlabel="Updates (thousands)",ylabel="Relative sine/cosine error")
                ea[row,seed].axvline(20,color=".6",ls=":",lw=.8)
            for col,step in enumerate((20000,50000,100000)):
                ax = axes[row,col]
                for seed,ls in ((0,"-"),(1,"--")):
                    stem = key(name,arm,seed,step)
                    if stem+"_gamma" not in arrays:
                        continue
                    lam = abs(H*arrays[stem+"_gamma"]); order = np.argsort(lam)
                    record = next(r for r in records if (r["target"],r["prescription"],r["seed"],r["step"]) == (name,arm,seed,step))
                    for k,freq in enumerate(frequencies):
                        partial = np.cumsum(arrays[stem+"_mode_contributions"][k,order])/record["target_modes"][k]
                        ax.plot(lam[order],partial,color=f"C{k}",ls=ls,lw=1.15)
                ax.axhline(1,color=".5",ls=":",lw=.8)
                ax.set_xscale("symlog",linthresh=1e-3,linscale=.4)
                ax.set_xlim(left=max(0.,ax.get_xlim()[0]))
                ax.set(title=f"{LABELS[row]} · {step//1000}k",xlabel="Include neurons with |hγⱼ| ≤ this value")
        handles = [Line2D([],[],color=f"C{k}",label=f"{freq} cycles/unit") for k,freq in enumerate(frequencies)]
        ea[0,0].legend(handles=handles,fontsize=8)
        axes[0,0].legend(handles=handles,fontsize=8)
        fig.supylabel("Net target-sine amplitude supplied by neurons included so far",fontsize=11)
        fig.suptitle(f"{TITLES[name]}: which learned scales supply each frequency?\n1 = target amplitude · seed 0 solid, seed 1 dashed · signed contributions can cancel · linear axis below 0.001")
        errors.suptitle(f"{TITLES[name]}: learning each target frequency\nSolid: executed readout · dashed: detached refit · errors include sine amplitude and cosine phase leakage")
        save(fig,output,f"contributions_{name}.png")
        save(errors,output,f"frequency_errors_{name}.png")


def main():
    records = json.loads((ROOT/"analysis/checkpoints.json").read_text())
    with np.load(ROOT/"analysis/neurons.npz") as source:
        arrays = dict(source)
    output = ROOT/"figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.18})
    histories(records,arrays,output)
    phases(records,output)
    distributions(arrays,output)
    frequencies(records,arrays,output)


if __name__ == "__main__":
    main()
