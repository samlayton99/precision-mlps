"""Training-aligned curves, phase paths and neuron distributions; no report prose."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
import numpy as np

from . import analysis, data, run, study

COLORS = dict(frozen="#777777",equal="#9467bd",sqrt_h_inv_h="#d97813",h_inv_h="#2378b5")
LOCAL_COLORS = {("sqrt_h_inv_h","global"):"#d97813",("sqrt_h_inv_h","local"):"#a13c11",
                ("h_inv_h","global"):"#2378b5",("h_inv_h","local"):"#159a8c"}
LABELS = dict(frozen="Frozen slopes",equal="Equal rates",sqrt_h_inv_h="Readout √h; slope 1/h",h_inv_h="Readout h; slope 1/h")


def color(row):
    return LOCAL_COLORS[row["setting"],row["h_policy"]] if row["stage"]=="local" else COLORS[row["setting"]]


def label(row):
    return LABELS[row["setting"]]+(" · "+row["h_policy"]+" rates" if row["stage"]=="local" else "")


def time_axis(ax,late=False):
    if late:
        ax.set(xlim=(50000,100000),xticks=[50000,75000,100000],xticklabels=["50k","75k","100k"])
    else:
        ax.set_xscale("symlog",linthresh=100)
        ax.set(xlim=(0,100000),xticks=[0,100,1000,10000,100000],xticklabels=["0","100","1k","10k","100k"])
    ax.set_xlabel("Update")


def history(rows,checkpoints,archives):
    fig,axs = plt.subplots(5,4,figsize=(18,13),layout="constrained",sharex="col")
    for seed,late in itertools.product(data.SEEDS,(False,True)):
        column=2*seed+int(late); axes=axs[:,column]
        for row in [r for r in rows if r["seed"]==seed]:
            if row["failed_at"]:
                axes[0].text(.02,.1+.07*study.SETTINGS.index(row["setting"]),
                    f'{label(row)} failed at {row["failed_at"]}',transform=axes[0].transAxes,fontsize=7)
                continue
            a=archives[row["group"]]; prefix=row["run_id"]+"_"; c=color(row)
            ages=a[prefix+"state_ages"]
            take=ages>=50000 if late else np.ones(len(ages),bool)
            w=a[prefix+"terminal_activity"]; w=w/w.sum()
            lam=abs(a[prefix+"gamma_history"])*a["h_ref"]
            impulse=abs(a[prefix+"impulse_history"])*a["h_ref"]
            if late:
                lam=lam-lam[np.flatnonzero(ages==50000)[0]]
            actual=np.array([analysis.weighted_quantiles(v,w) for v in lam])
            predicted=np.array([analysis.weighted_quantiles(v,w) for v in impulse])
            axes[1].fill_between(ages[take],actual[take,1],actual[take,5],color=c,alpha=.12)
            axes[1].plot(ages[take],actual[take,3],color=c)
            if not late: axes[1].plot(ages,predicted[:,3],color=c,ls="--",lw=.8)
            t=a[prefix+("window_ages" if late else "trace_ages")]
            values=a[prefix+"window"] if late else a[prefix+"trace"][:,0]
            use=t>=50000 if late else np.ones(len(t),bool)
            axes[0].plot(t[use],values[use],color=c,lw=.9)
            t=a[prefix+"validation_ages"]; use=t>=50000 if late else np.ones(len(t),bool)
            axes[0].plot(t[use],a[prefix+"validation"][use],color=c,ls="--",lw=.9)
            cp=checkpoints[row["run_id"]]
            if late: cp=[p for p in cp if p["step"]>=50000]
            t=np.array([p["step"] for p in cp])
            alignment=np.stack([a[prefix+f't{p["step"]}_alignment']**2 for p in cp])
            subspace,nearest=alignment.sum(axis=2)@w,alignment.max(axis=2)@w
            if late:
                subspace=subspace-subspace[0]; nearest=nearest-nearest[0]
            axes[2].plot(t,subspace,color=c)
            axes[2].plot(t,nearest,color=c,ls="--",lw=.8)
            axes[3].plot(t,[p["executed_test_mse"] for p in cp],color=c,marker=".",ms=3)
            axes[3].plot(t,[p["refits"][1]["test_mse"] for p in cp],color=c,ls="--",marker=".",ms=3)
            axes[4].plot(t,[p["executed_train_mse"]/max(p["refits"][1]["train_mse"],1e-300) for p in cp],color=c,marker=".",ms=3)
        axes[0].set_yscale("log"); axes[3].set_yscale("log"); axes[4].set_yscale("log")
        if late:
            axes[1].axhline(0,color="black",ls=":",lw=.7)
            axes[2].axhline(0,color="black",ls=":",lw=.7)
            axes[1].set_ylabel("Δ(|γ| h_ref) since 50k")
            axes[2].set_ylabel("Δ alignment² since 50k")
        else:
            axes[1].set_yscale("symlog",linthresh=1e-3); axes[1].set_ylim(bottom=0)
            axes[2].set_ylim(-.02,1.02)
        axes[4].axhline(1,color="black",ls=":",lw=.7)
        axes[0].set_title(f'Seed {seed} · '+("50k–100k" if late else "full history"))
        for ax in axes: time_axis(ax,late)
    for i,title in enumerate(("Training / validation MSE","|γ| h_ref · fixed activity weights",
                              "Direction alignment · fixed weights","Executed / refit test MSE","Training executed / refit MSE")):
        axs[i,0].set_ylabel(title)
    for i,items in ((0,[("-","Train: raw; late panels: trailing 2k"),("--","Validation: every 200")]),
                    (1,[("-","Activity-weighted median, 10–90% band"),("--","Initial-gradient impulse median")]),
                    (2,[("-","Relevant subspace"),("--","Nearest true direction")]),
                    (3,[("-","Executed"),("--","Detached readout refit")])):
        axs[i,0].legend(handles=[Line2D([],[],color="black",ls=s,label=t,lw=.8) for s,t in items],fontsize=7)
    return fig


def phase(rows,checkpoints,start=0):
    fig,axs=plt.subplots(1,2,figsize=(12,5.5),layout="constrained")
    for seed,ax in enumerate(axs):
        values=[]
        for row in [r for r in rows if r["seed"]==seed]:
            cp=[p for p in checkpoints[row["run_id"]] if p["step"]>=start]
            if not cp: continue
            x=np.array([p["refits"][1]["test_mse"] for p in cp])
            y=np.array([p["executed_test_mse"] for p in cp])
            ax.plot(x,y,".-",color=color(row),lw=1,ms=4)
            values.extend(x); values.extend(y)
            for i in range(1,len(cp)):
                ax.annotate("",xy=(x[i],y[i]),xytext=(x[i-1],y[i-1]),
                    arrowprops=dict(arrowstyle="->",color=color(row),lw=.6))
            for i,p in enumerate(cp):
                if p["step"] in (0,1000,20000,100000):
                    offset=(5,-12) if p["step"]==100000 else (5,10) if p["step"]==20000 else (3,3)
                    if row["stage"]=="local" and row["h_policy"]=="local" and p["step"] in (20000,100000):
                        offset=(offset[0],offset[1]+(12 if p["step"]==20000 else -12))
                    ax.annotate("0" if not p["step"] else f'{p["step"]//1000}k',(x[i],y[i]),
                                xytext=offset,textcoords="offset points",fontsize=7,color=color(row))
        if not values: continue
        low,high=min(values)*.65,max(values)*1.5
        ax.plot([low,high],[low,high],color="black",ls=":",lw=.8)
        ax.set(xscale="log",yscale="log",xlim=(low,high),ylim=(low,high),
               xlabel="Detached-refit test MSE",ylabel="Executed test MSE",title=f"Seed {seed}")
        ax.set_aspect("equal",adjustable="box")
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_minor_formatter(NullFormatter())
            if np.log10(high/low)<2:
                axis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.)))
                axis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(np.inf,np.inf)))
    return fig


def geometry(rows,archives):
    rows=sorted(rows,key=lambda r:(r["seed"],study.SETTINGS.index(r["setting"]),r["h_policy"]))
    fig,axs=plt.subplots(4,len(rows),figsize=(4.4*len(rows),12),layout="constrained",squeeze=False)
    for column,row in enumerate(rows):
        a=archives[row["group"]]; prefix=row["run_id"]+"_"; axes=axs[:,column]
        if row["failed_at"]: continue
        ages=a[prefix+"state_ages"]; gamma=a[prefix+"gamma_history"]
        activity=a[prefix+"terminal_activity"]; w=activity/activity.sum()
        quant=np.array([analysis.weighted_quantiles(abs(v),w) for v in gamma])
        impulse=np.array([analysis.weighted_quantiles(abs(v),w) for v in a[prefix+"impulse_history"]])
        axes[0].plot(ages,gamma,color="gray",alpha=.05,lw=.5)
        axes[0].fill_between(ages,quant[:,1],quant[:,5],color=color(row),alpha=.15)
        axes[0].plot(ages,quant[:,3],color=color(row),lw=1.7)
        axes[0].plot(ages,np.median(abs(gamma),axis=1),color="black",lw=.8,ls=":")
        axes[0].plot(ages,impulse[:,3],color="#a12775",ls="--",lw=1.)
        axes[0].set_yscale("symlog",linthresh=.01); time_axis(axes[0])
        axes[0].set_title(f'Seed {row["seed"]}\n{label(row)}',fontsize=9)
        terminal=prefix+"t100000_"; alignment=a[terminal+"alignment"]**2
        raw_gamma=abs(a[terminal+"gamma"])/row["input_scale"]
        sizes=3+15*np.minimum(activity/max(activity.mean(),1e-300),4)
        axes[1].scatter(raw_gamma,alignment.max(axis=1),c=alignment.argmax(axis=1),cmap="tab10",
                        vmin=0,vmax=9,s=sizes,alpha=.55,linewidths=0)
        frequencies=(2*np.pi*np.asarray(data.functions.FREQUENCIES[row["target"]])
                     if row["stage"]=="reproduction" else row["kappa"]*np.array([1.,2.,4.]))
        for omega in frequencies:
            axes[1].axvline(omega,color="gray",ls=":",lw=.7)
        axes[1].set(xscale="symlog",xlim=(0,None),xlabel="Raw |γ| · dotted lines: target ω",ylim=(-.02,1.02))
        axes[2].scatter(a[terminal+"centers"]*row["input_scale"],abs(a[terminal+"gamma"])*a["h_ref"],
            c=np.where(a[terminal+"c"]>=0,"#2378b5","#c53b39"),s=sizes,alpha=.5,linewidths=0)
        axes[2].set_yscale("symlog",linthresh=.001)
        axes[2].set(xlabel="Raw projected center",ylim=(0,None))
        for step,c in ((1000,"#bbbbbb"),(20000,"#888888"),(50000,"#555555"),(100000,color(row))):
            values=np.sort(abs(a[prefix+f"t{step}_c"])/a["alpha"])
            axes[3].plot(values,(np.arange(len(values))+.5)/len(values),color=c,label=f"{step//1000}k")
        axes[3].set_xscale("symlog",linthresh=1e-3)
        axes[3].set(xlim=(0,None),xlabel="|readout| / reference allowance α",ylim=(0,1))
    for i,title in enumerate(("Signed γ traces; |γ| summaries","Nearest-direction alignment²","|γ| h_ref at 100k","Neuron fraction")):
        axs[i,0].set_ylabel(title)
    axs[3,0].legend(fontsize=8)
    if rows[0]["stage"] != "reproduction":
        axs[1,0].legend(handles=[Line2D([],[],marker="o",ls="",color=plt.get_cmap("tab10")(i),
            label=f"Direction {i+1}",ms=4) for i in range(rows[0]["r"])],fontsize=7)
    return fig


def modes(rows,checkpoints):
    keys=list(dict.fromkeys((r["setting"],r["h_policy"]) for r in rows))
    fig,axs=plt.subplots(len(keys),2,figsize=(12,3.2*len(keys)),layout="constrained",squeeze=False)
    styles=("-","--",":","-.")
    frequencies=(data.functions.FREQUENCIES[rows[0]["target"]] if rows[0]["stage"]=="reproduction"
                 else rows[0]["kappa"]*np.array([1.,2.,4.]))
    for i,(setting,policy) in enumerate(keys):
        for seed in data.SEEDS:
            row=next(r for r in rows if (r["setting"],r["h_policy"],r["seed"])==(setting,policy,seed))
            cp=checkpoints[row["run_id"]]; ages=[p["step"] for p in cp]
            values=np.array([p["relative_mode_error"] for p in cp]); ax=axs[i,seed]
            for j in range(values.shape[1]):
                ax.plot(ages,values[:,j],color=plt.get_cmap("tab10")(j%len(frequencies)),
                        ls=styles[j//len(frequencies)],lw=1.)
            time_axis(ax); ax.set(yscale="log",ylabel="Relative sine/cosine coefficient error",
                                 title=f'Seed {seed} · {label(row)}')
    symbol,unit=("f","cycles/coordinate") if rows[0]["stage"]=="reproduction" else ("ω","rad/raw unit")
    handles=[Line2D([],[],color=plt.get_cmap("tab10")(i),label=f'{symbol}={float(f):g} {unit}') for i,f in enumerate(frequencies)]
    handles += [Line2D([],[],color="black",ls=styles[i],label=f"Direction {i+1}") for i in range(rows[0]["r"])]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8)
    return fig


def build(root):
    root=Path(root); directory=root/"figures"; directory.mkdir(exist_ok=True)
    endpoints=json.loads((root/"analysis/endpoints.json").read_text())
    records=json.loads((root/"analysis/checkpoints.json").read_text())
    checkpoints={r["run_id"]:sorted([p for p in records if p["run_id"]==r["run_id"]],key=lambda p:p["step"]) for r in endpoints}
    plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.18})
    made=[]

    def save(fig,name):
        fig.savefig(directory/name,dpi=140,bbox_inches="tight")
        plt.close(fig); made.append(name)

    families=list(dict.fromkeys((r["stage"],r["width"],r["target"],r["direction"]) for r in endpoints))
    for stage,width,target,direction in families:
        rows=[r for r in endpoints if (r["stage"],r["width"],r["target"],r["direction"])==(stage,width,target,direction)]
        archives={g:np.load(root/"analysis"/(g+".npz")) for g in dict.fromkeys(r["group"] for r in rows)}
        title=f'{stage.capitalize()} · W={width} · {target} · {direction} directions'
        stem=f'{stage}_W{width}_{target}_{direction}'
        handles=[Line2D([],[],color=color(r),label=label(r)) for r in rows if r["seed"]==0]
        fig=history(rows,checkpoints,archives)
        fig.suptitle(title+"\nFixed terminal activity weights; late scale/direction panels show changes since 50k")
        fig.legend(handles=handles,loc="outside lower center",ncol=2,fontsize=9)
        save(fig,stem+"_history.png")
        fig=phase(rows,checkpoints); fig.suptitle(title+"\nTrain-fitted readout, primary cutoff 1e-12; arrows follow updates")
        fig.legend(handles=handles,loc="outside lower center",ncol=2)
        save(fig,stem+"_phase.png")
        construction=[r for r in rows if r["setting"] in study.CONSTRUCTION]
        fig=phase(construction,checkpoints,start=20000)
        fig.suptitle(title+"\nConstruction prescriptions · 20k–100k; arrows follow updates")
        fig.legend(handles=[Line2D([],[],color=color(r),label=label(r)) for r in construction if r["seed"]==0],
                   loc="outside lower center",ncol=2)
        save(fig,stem+"_phase_late.png")
        subsets=([([r for r in construction if r["setting"]==s],"_"+s) for s in study.CONSTRUCTION]
                 if stage=="local" else [(construction,"")])
        for subset,suffix in subsets:
            fig=modes(subset,checkpoints)
            fig.suptitle(title+"\nEach target direction and frequency is shown separately")
            save(fig,stem+suffix+"_modes.png")
            if direction=="learned" or stage=="reproduction":
                fig=geometry(subset,archives)
                fig.suptitle(title+"\nGray: all signed slopes; color: fixed-activity |γ| median / 10–90%; black dotted: count median; magenta: initial impulse\n"
                    "Terminal scatter size: activity; alignment color: nearest true direction; center plot blue/red: readout sign")
                save(fig,stem+suffix+"_geometry.png")
        for archive in archives.values(): archive.close()
        print(json.dumps(dict(family=stem,figures=len(made))),flush=True)

    fig,axs=plt.subplots(2,3,figsize=(14,8),layout="constrained",sharex=True)
    for seed,r in itertools.product(data.SEEDS,data.RS):
        ax=axs[seed,data.RS.index(r)]
        for setting,direction in itertools.product(study.SETTINGS,("learned","oracle")):
            cases=sorted([x for x in endpoints if (x["stage"],x["seed"],x["r"],x["setting"],x["direction"])==
                          ("main",seed,r,setting,direction)],key=lambda x:x["kappa"])
            ax.plot([x["kappa"] for x in cases],[x["test_late_mean"] for x in cases],
                    color=COLORS[setting],ls="-" if direction=="learned" else "--",marker="o",ms=4)
        ax.set(yscale="log",xlabel="Frequency multiplier κ",ylabel="Late executed test MSE",title=f"r={r} · seed {seed}",xticks=data.KAPPAS)
    fig.suptitle("Width 512 · mean of ten final test checkpoints\nSolid: learned directions; dashed: oracle directions; each seed shown separately")
    fig.legend(handles=[Line2D([],[],color=COLORS[s],label=LABELS[s]) for s in study.SETTINGS],loc="outside lower center",ncol=2)
    save(fig,"accuracy_main.png")
    comparisons=[]
    for row in endpoints:
        if row["setting"] != "h_inv_h" or row["failed_at"]: continue
        other=next(r for r in endpoints if all(r[k]==row[k] for k in ("stage","width","target","direction","seed","h_policy")) and r["setting"]=="sqrt_h_inv_h")
        if other["failed_at"]: continue
        h,s=checkpoints[row["run_id"]][-1],checkpoints[other["run_id"]][-1]
        comparisons.append(dict(run_id_h=row["run_id"],run_id_sqrt=other["run_id"],
            executed_h_over_sqrt=row["test_late_mean"]/other["test_late_mean"],
            refit_h_over_sqrt=h["refits"][1]["test_mse"]/s["refits"][1]["test_mse"]))
    run.io.write_json(root/"analysis/comparisons.json",comparisons)
    run.io.write_json(root/"figure_manifest.json",dict(source_sha256=run.sha(__file__),
        checkpoints_sha256=run.sha(root/"analysis/checkpoints.json"),
        endpoints_sha256=run.sha(root/"analysis/endpoints.json"),figures=made))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=study.ROOT)
    build(parser.parse_args().root)
