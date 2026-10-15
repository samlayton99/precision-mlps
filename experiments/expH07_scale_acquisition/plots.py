"""Figures and numerical comparisons only; report prose is authored separately."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from . import data, run, study

COLORS = {"frozen":"#737373", "equal":"#2878b5", "selected":"#df7a19", "equal|selected":"#2878b5"}
LABELS = {"frozen":"Frozen slopes", "equal":"Equal readout/slope rates", "selected":"Selected rates",
          "equal|selected":"Equal / selected rates"}


def build(root):
    root = Path(root)
    selection = json.loads((root/"selection.json").read_text())["selected"]
    if selection is None:
        raise ValueError("No eligible learned-slope setting; report the discovery failure")
    endpoints = json.loads((root/"analysis"/"endpoints.json").read_text())
    checkpoints = json.loads((root/"analysis"/"checkpoints.json").read_text())
    directory = root/"figures";directory.mkdir(exist_ok=True)
    by_id = {r["run_id"]:r for r in endpoints}
    histories = {rid:sorted([r for r in checkpoints if r["run_id"] == rid],key=lambda r:r["step"]) for rid in by_id}
    terminal = {rid:next((r for r in records if r["step"] == data.STEPS),None) for rid,records in histories.items()}
    focus = []
    for row in endpoints:
        if row["rate_c"] != selection["rate_c"] or row["rate_gamma"] not in (0.,selection["rate_c"],selection["rate_gamma"]):
            continue
        treatment = "frozen" if row["rate_gamma"] == 0 else "equal" if row["rate_gamma"] == selection["rate_c"] else "selected"
        if row["rate_gamma"] == selection["rate_gamma"] == selection["rate_c"]:
            treatment = "equal|selected"
        focus.append({**row,"plot_treatment":treatment})
    treatments = list(dict.fromkeys(r["plot_treatment"] for r in focus))
    targets = [(r,k) for r in data.RS for k in data.KAPPAS]
    plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.18,"figure.dpi":120})
    made = []

    @lru_cache(maxsize=4)
    def arrays(group):
        with np.load(root/"analysis"/(group+".npz")) as archive:
            return {key:archive[key] for key in archive.files}

    def save(fig,name):
        fig.savefig(directory/name,dpi=150,bbox_inches="tight")
        plt.close(fig);made.append(name)

    def selected_rows(r,k,direction=None,seed=None):
        return [row for row in focus if row["r"] == r and row["kappa"] == k
                and (direction is None or row["direction"] == direction)
                and (seed is None or row["seed"] == seed) and terminal[row["run_id"]] is not None]

    handles = [Line2D([0],[0],color=COLORS[t],label=LABELS[t]) for t in treatments]
    seed_handles = [Line2D([0],[0],color="black",ls="-" if s == 0 else "--",label=f"Seed {s}") for s in data.SEEDS]
    direction_handles = [Line2D([0],[0],color="black",ls="-" if d == "learned" else "--",label=d.capitalize()+" directions") for d in study.DIRECTIONS]

    fig,axs = plt.subplots(2,2,figsize=(12,6.5),layout="constrained")
    discovery = [r for r in endpoints if r["stage"] == "discovery"]
    positive = [r["validation_late_mean"] for r in discovery if r["validation_late_mean"] is not None and r["validation_late_mean"] > 0]
    lo,hi = np.log10(min(positive)),np.log10(max(positive))
    for i,direction in enumerate(study.DIRECTIONS):
        for j,seed in enumerate(data.SEEDS):
            ax=axs[i,j];values=np.full((3,5),np.nan)
            for row in discovery:
                if row["direction"] == direction and row["seed"] == seed and row["validation_late_mean"] is not None:
                    values[study.READOUT_RATES.index(row["rate_c"]),study.SLOPE_RATES.index(row["rate_gamma"])]=row["validation_late_mean"]
            im=ax.imshow(np.log10(values),vmin=lo,vmax=hi,cmap="viridis",aspect="auto")
            for ii,jj in np.ndindex(values.shape):
                if np.isfinite(values[ii,jj]):
                    ax.text(jj,ii,f"{values[ii,jj]:.1e}",ha="center",va="center",fontsize=8,
                            color="white" if np.log10(values[ii,jj]) < (lo+hi)/2 else "black")
            ax.set_xticks(range(5),["Frozen","1e-4","1e-3","1e-2","1e-1"])
            ax.set_yticks(range(3),["1e-4","1e-3","1e-2"])
            ax.set(xlabel="Slope learning rate",ylabel="Readout / bias learning rate",title=f"{direction.capitalize()} directions · seed {seed}")
            ax.grid(False)
            if direction == "learned":
                ax.add_patch(Rectangle((study.SLOPE_RATES.index(selection["rate_gamma"])-.5,
                                       study.READOUT_RATES.index(selection["rate_c"])-.5),1,1,
                                      fill=False,edgecolor="#ff4c66",lw=2.5))
    fig.colorbar(im,ax=axs,label="log10 late validation MSE",shrink=.85)
    fig.suptitle("Rate study: r = 2, frequency multiplier = 1; common selected cell outlined")
    save(fig,"discovery_rates.png")

    fig,axs=plt.subplots(2,2,figsize=(14,7),layout="constrained")
    for row in focus:
        end=terminal[row["run_id"]]
        if end is None or row["test_late_mean"] is None:continue
        i=study.DIRECTIONS.index(row["direction"])
        offset=.18*(treatments.index(row["plot_treatment"])-(len(treatments)-1)/2)+(.025 if row["seed"] else -.025)
        position=targets.index((row["r"],row["kappa"]))+offset
        color=COLORS[row["plot_treatment"]];marker="o" if row["seed"] == 0 else "^"
        axs[i,0].scatter(position,row["test_late_mean"],color=color,marker=marker,s=28)
        fits=[r["test_mse"] for r in end["refits"]]
        axs[i,1].plot([position,position],[min(fits),max(fits)],color=color,alpha=.45,lw=1)
        axs[i,1].scatter(position,fits[1],color=color,marker=marker,s=28)
    for i,direction in enumerate(study.DIRECTIONS):
        for j,name in enumerate(("Late executed test MSE","Terminal detached-refit test MSE")):
            axs[i,j].set(yscale="log",title=f"{direction.capitalize()} directions · {name}",ylabel="MSE")
            axs[i,j].set_xticks(range(9),[f"r={r}\nκ={k:g}" for r,k in targets])
    fig.legend(handles=handles+[Line2D([0],[0],color="black",marker="o",ls="",label="Seed 0"),
                                Line2D([0],[0],color="black",marker="^",ls="",label="Seed 1")],loc="outside upper center",ncol=5)
    save(fig,"accuracy_across_targets.png")

    for direction in study.DIRECTIONS:
        fig,axs=plt.subplots(3,3,figsize=(14,10),layout="constrained")
        for i,r in enumerate(data.RS):
            for j,kappa in enumerate(data.KAPPAS):
                ax=axs[i,j]
                for row in selected_rows(r,kappa,direction):
                    saved=arrays(row["group"]);prefix=row["run_id"]
                    color=COLORS[row["plot_treatment"]];style="-" if row["seed"] == 0 else "--"
                    ax.plot(saved[prefix+"_window_ages"],saved[prefix+"_window"],color=color,ls=style,lw=1.2)
                    history=histories[prefix]
                    ax.scatter([a["step"] for a in history],[a["executed_test_mse"] for a in history],
                               facecolors="none",edgecolors=color,s=18,marker="o" if row["seed"] == 0 else "^")
                ax.set_xscale("symlog",linthresh=100)
                ax.set(yscale="log",xlim=(0,data.STEPS),xlabel="Update",ylabel="MSE",
                       title=f"{direction.capitalize()} directions · r={r}, κ={kappa:g}")
        fig.legend(handles=handles+seed_handles+[Line2D([0],[0],color="black",lw=1.2,label="Train: trailing 2k mean"),
                   Line2D([0],[0],color="black",marker="o",mfc="none",ls="",label="Test checkpoints")],
                   loc="outside upper center",ncol=4)
        save(fig,f"convergence_{direction}.png")

    moving=[t for t in treatments if t != "frozen"]
    fig,axs=plt.subplots(2,len(moving),figsize=(11,7),layout="constrained",squeeze=False,sharey=True)
    for i,seed in enumerate(data.SEEDS):
        for j,treatment in enumerate(moving):
            ax=axs[i,j]
            row=next((a for a in selected_rows(2,1.,"learned",seed) if a["plot_treatment"] == treatment),None)
            if row is None:continue
            saved=arrays(row["group"]);history=histories[row["run_id"]]
            gamma=np.stack([saved[row["run_id"]+f"_t{a['step']}_gamma"] for a in history])
            ax.plot([a["step"] for a in history],gamma,color=COLORS[treatment],alpha=.06,lw=.6)
            ax.set_xscale("symlog",linthresh=100)
            ax.set_yscale("symlog",linthresh=1)
            ax.set(xlim=(0,data.STEPS),xlabel="Update",ylabel="Signed physical slope γ",
                   title=f"{LABELS[treatment]} · seed {seed}")
    fig.suptitle("Discovery target r=2, κ=1: all 512 neuron slope histories; learned directions")
    save(fig,"signed_slope_histories.png")

    fig,axs=plt.subplots(2,len(treatments),figsize=(14,8),layout="constrained",squeeze=False)
    for i,seed in enumerate(data.SEEDS):
        for j,treatment in enumerate(treatments):
            ax=axs[i,j];values=np.full((9,5),np.nan)
            for row in focus:
                if row["direction"] != "learned" or row["seed"] != seed or row["plot_treatment"] != treatment:continue
                record=terminal[row["run_id"]]
                if record is None:continue
                index=targets.index((row["r"],row["kappa"]))
                values[index,:row["r"]]=record["per_direction_activity_mass"]
                values[index,4]=max(0.,1-record["activity_subspace_mass"])
            im=ax.imshow(values,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
            for ii,jj in np.ndindex(values.shape):
                if np.isfinite(values[ii,jj]):
                    ax.text(jj,ii,f"{values[ii,jj]:.2f}",ha="center",va="center",fontsize=8,
                            color="white" if values[ii,jj]>.55 else "black")
            ax.set_xticks(range(5),["v1","v2","v3","v4","Outside"])
            ax.set_yticks(range(9),[f"r={r}, κ={k:g}" for r,k in targets])
            ax.set_title(f"{LABELS[treatment]} · seed {seed}");ax.grid(False)
    fig.colorbar(im,ax=axs,label="Activity-weighted squared alignment",shrink=.8)
    fig.suptitle("Learned directions at 100k: allocation to each relevant direction and its complement")
    save(fig,"direction_allocation.png")

    for r in data.RS:
        for direction in study.DIRECTIONS:
            fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained")
            for i,seed in enumerate(data.SEEDS):
                for j,kappa in enumerate(data.KAPPAS):
                    ax=axs[i,j]
                    for row in selected_rows(r,kappa,direction,seed):
                        history=histories[row["run_id"]]
                        e=[a["executed_test_mse"] for a in history];ref=[a["refits"][1]["test_mse"] for a in history]
                        color=COLORS[row["plot_treatment"]]
                        ax.plot(ref,e,color=color,lw=1.3,alpha=.9)
                        ax.scatter(ref[-1],e[-1],color=color,marker="*",s=65)
                        for index in range(1,len(history)):
                            ax.annotate("",xy=(ref[index],e[index]),xytext=(ref[index-1],e[index-1]),
                                        arrowprops=dict(arrowstyle="->",color=color,lw=.6,alpha=.45,mutation_scale=6))
                        for age,marker in ((1000,"o"),(20000,"s"),(50000,"D")):
                            found=next((a for a in history if a["step"] == age),None)
                            if found:ax.scatter(found["refits"][1]["test_mse"],found["executed_test_mse"],color=color,marker=marker,s=13)
                    ax.set(xscale="log",yscale="log",xlabel="Detached-refit test MSE",ylabel="Executed test MSE",
                           title=f"{direction.capitalize()} · r={r}, κ={kappa:g} · seed {seed}")
                    xlim,ylim=ax.get_xlim(),ax.get_ylim()
                    low=max(xlim[0],ylim[0]);high=min(xlim[1],ylim[1])
                    if low < high:ax.plot([low,high],[low,high],color="black",alpha=.25,lw=.8)
                    ax.set(xlim=xlim,ylim=ylim)
            age_handles=[Line2D([0],[0],color="black",ls="",marker=m,label=l,ms=5)
                         for m,l in (("o","1k"),("s","20k"),("D","50k"),("*","100k"))]
            fig.legend(handles=handles+age_handles,loc="outside upper center",ncol=4)
            save(fig,f"phase_r{r}{'_oracle' if direction == 'oracle' else ''}.png")

        fig,axs=plt.subplots(4,3,figsize=(14,12),layout="constrained")
        for j,kappa in enumerate(data.KAPPAS):
            for row in selected_rows(r,kappa,"learned"):
                history=histories[row["run_id"]];ages=[a["step"] for a in history]
                color=COLORS[row["plot_treatment"]];style="-" if row["seed"] == 0 else "--"
                axs[0,j].plot(ages,[a["scale_quantiles"][3] for a in history],color=color,ls=style)
                axs[0,j].fill_between(ages,[a["scale_quantiles"][1] for a in history],[a["scale_quantiles"][5] for a in history],color=color,alpha=.055)
                axs[1,j].plot(ages,[a["activity_scale_quantiles"][3] for a in history],color=color,ls=style)
                axs[1,j].fill_between(ages,[a["activity_scale_quantiles"][1] for a in history],
                                      [a["activity_scale_quantiles"][5] for a in history],color=color,alpha=.055)
                axs[2,j].plot(ages,[a["activity_subspace_mass"] for a in history],color=color,ls=style)
                axs[3,j].plot(ages,[a["basis_remainder_mse"] for a in history],color=color,ls=style)
            axs[0,j].set_yscale("symlog",linthresh=1e-6)
            axs[0,j].set(title=f"Learned directions · r={r}, κ={kappa:g}",ylabel="Count scale median; 10–90%")
            axs[1,j].set(yscale="log",ylabel="Activity-weighted scale; 10–90%")
            axs[2,j].set(ylim=(-.02,1.02),ylabel="Activity-weighted subspace mass")
            axs[2,j].axhline(r/data.D,color="black",ls=":",lw=.8,alpha=.5)
            axs[3,j].set(yscale="log",ylabel="MSE outside target sine/cosine basis")
            for i in range(4):
                axs[i,j].set_xscale("symlog",linthresh=100)
                axs[i,j].set(xlim=(0,data.STEPS),xlabel="Update")
        fig.legend(handles=handles+seed_handles,loc="outside upper center",ncol=5)
        save(fig,f"geometry_r{r}.png")

        fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained")
        for i,seed in enumerate(data.SEEDS):
            for j,kappa in enumerate(data.KAPPAS):
                ax=axs[i,j]
                for row in selected_rows(r,kappa,"learned",seed):
                    saved=arrays(row["group"]);prefix=row["run_id"]+"_t100000_"
                    scale=saved[prefix+"scale"];alignment=np.max(abs(saved[prefix+"alignment"]),axis=1)
                    activity=saved[prefix+"activity"]
                    sizes=3+12*np.minimum(activity/max(activity.mean(),1e-30),5)
                    ax.scatter(scale,alignment,s=sizes,alpha=.24,color=COLORS[row["plot_treatment"]],edgecolors="none")
                ax.set_xscale("symlog",linthresh=1e-3)
                ax.set(ylim=(-.02,1.02),xlabel="Projected-data scale |γ| std(u·x)",ylabel="Best target-direction alignment",title=f"r={r}, κ={kappa:g} · seed {seed}")
        fig.legend(handles=handles,loc="outside upper center",ncol=3)
        save(fig,f"scale_alignment_r{r}.png")

        fig,axs=plt.subplots(2,3,figsize=(14,7),layout="constrained")
        for i,seed in enumerate(data.SEEDS):
            for j,kappa in enumerate(data.KAPPAS):
                ax=axs[i,j]
                for row in selected_rows(r,kappa,seed=seed):
                    record=terminal[row["run_id"]];errors=np.array(record["basis_coefficient_errors"])
                    sine=errors[1:1+3*r].reshape(r,3);cosine=errors[1+3*r:].reshape(r,3)
                    true=1/(np.sqrt(r)*data.normalization(kappa))
                    relative=np.sqrt(np.mean(sine*sine+cosine*cosine,axis=0))/true
                    ax.plot(kappa*np.array([1.,2.,4.]),relative,color=COLORS[row["plot_treatment"]],
                            ls="-" if row["direction"] == "learned" else "--",marker="o",ms=4)
                ax.set(xscale="log",yscale="log",xlabel="Frequency (radians / projected-input unit)",ylabel="Relative component coefficient error",title=f"r={r}, κ={kappa:g} · seed {seed}")
                ax.set_xticks(kappa*np.array([1.,2.,4.]),[f"{f:g}" for f in kappa*np.array([1.,2.,4.])])
        fig.legend(handles=handles+direction_handles,loc="outside upper center",ncol=5)
        save(fig,f"components_r{r}.png")

    comparisons=[]
    for r,kappa in targets:
        for direction in study.DIRECTIONS:
            for seed in data.SEEDS:
                rows=selected_rows(r,kappa,direction,seed)
                chosen=next((a for a in rows if "selected" in a["plot_treatment"]),None)
                if chosen is None:continue
                ce=terminal[chosen["run_id"]]
                for reference in rows:
                    if reference["plot_treatment"] == "selected":continue
                    re=terminal[reference["run_id"]]
                    comparisons.append(dict(r=r,kappa=kappa,direction=direction,seed=seed,reference=reference["plot_treatment"],
                        selected_run_id=chosen["run_id"],reference_run_id=reference["run_id"],
                        reference_over_selected_test=reference["test_late_mean"]/chosen["test_late_mean"],
                        reference_over_selected_refit=[a["test_mse"]/b["test_mse"] for a,b in zip(re["refits"],ce["refits"])],
                        selected_terminal_scale_median=ce["scale_quantiles"][3],
                        selected_terminal_activity_mass=ce["activity_subspace_mass"]))
    run.io.write_json(root/"analysis"/"comparisons.json",comparisons)
    run.io.write_json(root/"figure_manifest.json",dict(figures=made,plot_source_sha256=run.sha(__file__),
                        endpoint_source_sha256=run.sha(root/"analysis"/"endpoints.json"),
                        checkpoint_source_sha256=run.sha(root/"analysis"/"checkpoints.json")))
    print(json.dumps(dict(figures=len(made),comparisons=len(comparisons))),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    build(parser.parse_args().root)
