"""Target-resolved figures from verified function-sweep artifacts."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator
import numpy as np

from . import function_sweep_100k as study, diagnostics
from .function_sweep_100k_analysis import ROOT, paired_scores

COLORS = {"A":"#1764ab","C":"#d87816"}
TITLES = dict(zip(study.TARGETS,("Sine 1","Sine 4","Sine 16","Mixed 1 + 0.1 × 10",
    "Equal sines 1 + 10","Three sines","Five equal sines","Five decaying sines",
    "Five phase-shifted sines","Quadratic","Runge","Narrow shifted Runge",
    "Chirp 1 → 16","Wavepacket","Tanh step","Cusp (nonsmooth)")))
ROWS = study.manifest()
AGES = (1000,20000,50000,100000)


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=150)
    plt.close(fig)


def case_id(name,arm,seed):
    return next(r["run_id"] for r in ROWS if (r["target"],r["setting"],r["seed"])==(name,arm,seed))


def trajectory(records,name,arm,seed):
    identity = case_id(name,arm,seed)
    return sorted([r for r in records if r["run_id"]==identity and not r["failed_at"]],key=lambda r:r["step"])


def legend():
    return [Line2D([],[],color=color,label=f"{arm}: readout {'h' if arm=='A' else '√h'}") for arm,color in COLORS.items()]


def target_shapes(out):
    fig,axes = plt.subplots(4,4,figsize=(15,10),layout="constrained")
    x = np.linspace(-1,1,4097)
    for ax,name in zip(axes.flat,study.TARGETS):
        ax.plot(x,study.target(x,name,np),color="#34495e",lw=1)
        ax.set(title=TITLES[name],xlabel="x",ylabel="Unit-RMS target")
        ax.grid(alpha=.15)
    fig.suptitle("Sixteen functions · continuous unit RMS on [−1,1], no mean subtraction",fontsize=14)
    save(fig,out,"target_shapes")


def overview(endpoints,windows,out):
    paired = [r for r in paired_scores(endpoints) if r["step"]==100000]
    fig,ax = plt.subplots(figsize=(12,8),layout="constrained")
    for i,row in enumerate(paired):
        for arm,offset in (("A",-.13),("C",.13)):
            color = COLORS[arm]
            y = i+offset
            a,b,mean = [row[f"{arm}_{key}"] for key in ("seed0","seed1","mean")]
            if mean is None:
                ax.text(1.,y,"incomplete",color=color)
                continue
            ax.plot([a,b],[y,y],color=color,lw=2,alpha=.4)
            for value,marker in ((a,"o"),(b,"^")):
                ax.scatter(value,y,color=color,s=30,marker=marker,facecolors="none")
            ax.scatter(mean,y,color=color,s=40,marker="D",edgecolors="white",linewidths=.5)
    ax.set_xscale("log")
    ax.set(yticks=np.arange(16),yticklabels=[TITLES[r["target"]] for r in paired],
        xlabel="Final 2k-update mean training MSE",title="100k accuracy · two seeds per readout setting")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend(handles=legend()+[Line2D([],[],color=".4",marker="D",ls="",label="Two-seed arithmetic mean"),
        *[Line2D([],[],color=".4",marker=m,markerfacecolor="none",ls="",label=f"Seed {s}")
          for s,m in ((0,"o"),(1,"^"))]],loc="lower right",fontsize=9)
    save(fig,out,"final_accuracy")
    fig,axes = plt.subplots(4,4,figsize=(17,12),layout="constrained")
    for ax,name in zip(axes.flat,study.TARGETS):
        for arm,color in COLORS.items():
            for seed,ls in ((0,"-"),(1,"--")):
                curve = windows[case_id(name,arm,seed)+"_window"]
                idx = np.unique(np.r_[np.arange(0,len(curve),100),len(curve)-1]).astype(int)
                ax.semilogy((idx+2000)/1000,curve[idx],color=color,ls=ls,lw=1.)
        ax.set(title=TITLES[name],xlabel="Updates (thousands)",ylabel="Trailing 2k MSE")
        ax.grid(alpha=.15)
    fig.legend(handles=legend()+[Line2D([],[],color="k",ls=ls,label=f"Seed {s}") for s,ls in ((0,"-"),(1,"--"))],
               loc="outside upper center",ncol=4)
    save(fig,out,"learning_histories")


def details(name,records,arrays,out):
    fig,axes = plt.subplots(2,4,figsize=(18,8.5),layout="constrained")
    for seed in (0,1):
        phase,history,cdf,scale = axes[seed]
        for arm,color in COLORS.items():
            rows = trajectory(records,name,arm,seed)
            rows1 = [r for r in rows if r["step"]>=1000]
            xs = [r["refits"][1]["midpoint_mse"] for r in rows1]
            ys = [r["executed_midpoint_mse"] for r in rows1]
            phase.loglog(xs,ys,color=color,lw=1)
            for i in range(1,len(rows1)):
                phase.annotate("",xy=(xs[i],ys[i]),xytext=(xs[i-1],ys[i-1]),
                    arrowprops=dict(arrowstyle="->",color=color,lw=.6,mutation_scale=7))
            for age,marker in zip(AGES,("o","s","D","^")):
                for x,y,row in zip(xs,ys,rows1):
                    if row["step"]==age:
                        phase.scatter(x,y,color=color,marker=marker,s=30,edgecolors="black",linewidths=.4,zorder=4)
            identity = case_id(name,arm,seed)
            curve = arrays[identity+"_window"]
            idx = np.unique(np.r_[np.arange(0,len(curve),100),len(curve)-1]).astype(int)
            history.semilogy((idx+2000)/1000,curve[idx],color=color,lw=1)
            history.semilogy([r["step"]/1000 for r in rows1],xs,color=color,ls=":",lw=1.2)
            stem = identity+"_t100000"
            if stem+"_gamma" in arrays:
                lam = abs(2/467*arrays[stem+"_gamma"])
                weight = arrays[stem+"_activity"]
                order = np.argsort(lam)
                cdf.plot(lam[order],np.arange(1,len(lam)+1)/len(lam),color=color,lw=1.2)
                if weight.sum():
                    cdf.plot(lam[order],np.cumsum(weight[order])/weight.sum(),color=color,ls=":",lw=1.5)
            ages = [r["step"]/1000 for r in rows]
            quantiles = np.array([r["lambda_quantiles"] for r in rows])
            scale.fill_between(ages,quantiles[:,1],quantiles[:,3],color=color,alpha=.10)
            scale.plot(ages,quantiles[:,2],color=color,lw=1.2)
            scale.plot(ages,[r["activity_weighted_lambda_quantiles"][1] for r in rows],color=color,ls=":",lw=1.5)
        limits = phase.get_xlim(),phase.get_ylim()
        lo,hi = min(limits[0][0],limits[1][0]),max(limits[0][1],limits[1][1])
        phase.plot([lo,hi],[lo,hi],color=".5",ls=":",lw=.7)
        phase.set(xlim=limits[0],ylim=limits[1],xlabel="Detached-refit MSE R",ylabel="Executed MSE E",
                  title=f"Seed {seed} · phase trajectory\n1k ○ · 20k □ · 50k ◇ · 100k △")
        phase.xaxis.set_major_locator(LogLocator(base=10,numticks=5))
        phase.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
        history.set(title=f"Seed {seed} · error over time\nSolid: 2k window; dotted: refit",xlabel="Updates (thousands)",ylabel="MSE")
        cdf.set(title=f"Seed {seed} · final scale CDF\nSolid: counts; dotted: contribution",xlabel="|hγⱼ|",ylabel="Cumulative fraction",ylim=(0,1.02))
        cdf.set_xscale("symlog",linthresh=1e-3,linscale=.4)
        cdf.set_xlim(left=0)
        scale.set(title=f"Seed {seed} · scale evolution\nMedians; shade: count 10–90%",xlabel="Updates (thousands)",ylabel="|hγⱼ|")
        scale.set_yscale("symlog",linthresh=1e-3,linscale=.4)
        scale.set_ylim(bottom=0)
        for ax in axes[seed]:
            ax.grid(alpha=.12)
    fig.suptitle(f"{TITLES[name]} · Adam, η₀=0.001 · slope 1/h · centers √h · refit cutoff 10⁻¹²",fontsize=13)
    fig.legend(handles=legend(),loc="outside lower center",ncol=2)
    save(fig,out,f"details_{name}")


def geometry(name,arrays,out):
    fig,axes = plt.subplots(4,4,figsize=(16,12),layout="constrained",sharex=True,sharey=True)
    all_lam,all_centers = [],[]
    for row,(arm,seed) in enumerate((a,s) for a in COLORS for s in (0,1)):
        for col,age in enumerate(AGES):
            ax = axes[row,col]
            stem = f"{case_id(name,arm,seed)}_t{age}"
            if stem+"_gamma" not in arrays:
                continue
            lam,centers,weight = [arrays[stem+"_"+key] for key in ("gamma","centers","activity")]
            all_lam.extend(abs(2/467*lam))
            all_centers.extend(centers)
            weight = weight/weight.sum() if weight.sum() else np.zeros_like(weight)
            ax.scatter(centers,abs(2/467*lam),c=np.maximum(weight,1e-8),cmap="viridis",
                norm=LogNorm(1e-8,.1),s=8,alpha=.7,rasterized=True)
            ax.set(title=f"{arm} · seed {seed} · {age//1000}k",xlabel="Center xⱼ",ylabel="|hγⱼ|")
            ax.set_yscale("symlog",linthresh=1e-3,linscale=.4)
            for edge in (-1,1):
                ax.axvline(edge,color=".55",ls=":",lw=.7)
    if all_lam:
        axes[0,0].set_ylim(0,max(all_lam)*1.15)
        left,right = min(all_centers),max(all_centers)
        padding = .03*max(right-left,1.)
        axes[0,0].set_xlim(left-padding,right+padding)
    fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(1e-8,.1),cmap="viridis"),ax=axes,shrink=.7,
                 label="Normalized |cⱼ| × std(tanh feature)")
    fig.suptitle(f"{TITLES[name]} · geometry through training · all 512 neurons\nA: readout h; C: readout √h; common axes across ages and seeds",fontsize=13)
    save(fig,out,f"geometry_{name}")


def frequencies(name,records,arrays,out):
    freq = study.FREQUENCIES[name]
    fig,axes = plt.subplots(2,4,figsize=(18,8),layout="constrained")
    for seed in (0,1):
        for col,arm in enumerate(COLORS):
            error,cdf = axes[seed,2*col:2*col+2]
            rows = trajectory(records,name,arm,seed)
            ages = [r["step"]/1000 for r in rows]
            stem = case_id(name,arm,seed)+"_t100000"
            lam = abs(2/467*arrays[stem+"_gamma"]) if stem+"_gamma" in arrays else None
            for j,k in enumerate(freq):
                color = f"C{j}"
                for ls,results in (("-",[r["frequency_error"] for r in rows]),
                                   (":",[r["refits"][1]["frequency_error"] for r in rows])):
                    error.semilogy(ages,[r["relative_amplitude_phase_error"][j] for r in results],color=color,ls=ls,lw=1)
                if lam is not None:
                    contributions = arrays[stem+"_mode_contributions"]
                    weight = np.hypot(contributions[j],contributions[j+len(freq)])
                    order = np.argsort(lam)
                    if weight.sum():
                        cdf.plot(lam[order],np.cumsum(weight[order])/weight.sum(),color=color,lw=1.4)
            error.set(title=f"{arm} · seed {seed}\nSolid: executed; dotted: refit",xlabel="Updates (thousands)",ylabel="Relative mode-pair error")
            cdf.set(title=f"{arm} · seed {seed} · 100k\nFrequency-contribution magnitude CDF",xlabel="|hγⱼ|",ylabel="Cumulative fraction",ylim=(0,1.02))
            cdf.set_xscale("symlog",linthresh=1e-3,linscale=.4)
            cdf.set_xlim(left=0)
            error.grid(alpha=.15)
            cdf.grid(alpha=.15)
    fig.suptitle(f"{TITLES[name]} · sine/cosine pair diagnostics\nCDF weights measure contributions before cancellation; they are not unique frequency assignments",fontsize=13)
    fig.legend(handles=[Line2D([],[],color=f"C{j}",label=f"k={k}") for j,k in enumerate(freq)],loc="outside lower center",ncol=len(freq))
    save(fig,out,f"frequency_{name}")


def residuals(name,arrays,out):
    fig,axes = plt.subplots(4,3,figsize=(15,11),layout="constrained",sharex=True,sharey="row")
    xe = diagnostics.midpoint_grid(32768)
    for row,(arm,seed) in enumerate((a,s) for a in COLORS for s in (0,1)):
        for col,age in enumerate((20000,50000,100000)):
            ax = axes[row,col]
            stem = f"{case_id(name,arm,seed)}_t{age}"
            for field,color in (("executed_residual","#1764ab"),("refit_residual","#d87816")):
                if stem+"_"+field in arrays:
                    ax.semilogy(xe[::8],np.maximum(abs(arrays[stem+"_"+field][::8]),1e-20),color=color,lw=.7)
            ax.set(title=f"{arm} · seed {seed} · {age//1000}k",xlabel="x",ylabel="Absolute residual")
            ax.grid(alpha=.15)
    fig.suptitle(f"{TITLES[name]} · spatial residual evolution\nBlue: executed; orange: detached refit (cutoff 10⁻¹²); common vertical scale within each row",fontsize=13)
    save(fig,out,f"residual_{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",action="append",choices=study.TARGETS)
    args = parser.parse_args()
    names = args.target or study.TARGETS
    out = ROOT/"figures"
    out.mkdir(exist_ok=True)
    target_shapes(out)
    endpoints,windows = [],{}
    for name in names:
        records,arrays = [],{}
        groups = list(dict.fromkeys(r["group"] for r in ROWS if r["target"]==name))
        for group in groups:
            saved = json.loads((ROOT/"analysis"/f"{group}.json").read_text())
            records.extend(saved["checkpoints"])
            endpoints.extend(saved["endpoints"])
            with np.load(ROOT/"analysis"/f"{group}.npz") as archive:
                arrays.update(dict(archive))
        windows.update({k:v for k,v in arrays.items() if k.endswith("_window")})
        details(name,records,arrays,out)
        geometry(name,arrays,out)
        if name in study.FREQUENCIES:
            frequencies(name,records,arrays,out)
        else:
            residuals(name,arrays,out)
        print(name,"figures saved",flush=True)
    if not args.target:
        overview(endpoints,windows,out)


if __name__ == "__main__":
    main()
