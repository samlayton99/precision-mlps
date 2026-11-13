"""The bounded sine-mixture loss/frequency diagnostic and its evidence artifacts."""
import csv
import gzip
import json
from pathlib import Path

CAMPAIGN = "modal-spectrum-diagnostic-20261113"
SEEDS = (20,21,22)


def manifest(root):
    root=Path(root);tasks=[]
    for seed in SEEDS:
        for variant,features in (("wang-lai-sine",16),("spectrum-l10",16),("spectrum-l10",32)):
            for power in (2,10):
                family=f"{'sine' if variant=='wang-lai-sine' else 'spectrum'}-f{features}-h16-p{power}"
                tasks.append(dict(variant=variant,feature_width=features,hidden_width=16,
                                  loss_power=power,family=family,seed=seed))
        for width in (113,214):
            tasks.append(dict(variant="repeated-tanh",correction_width=width,loss_power=2,
                              family=f"tanh-w{width}-p2",seed=seed))
    for task in tasks:
        task.update(target="sine_mixture",campaign=CAMPAIGN,
            parent=str(root/"parents"/str(task["seed"])/"parent"),
            run_name=f"mix-s{task['seed']}-{task['family']}",job_type="spectrum-diagnostic",
            step_metric="new_updates",save_training_residual=True,spectral_diagnostics=True)
    return sorted(tasks,key=lambda t:(t["seed"],t["family"]!="spectrum-f16-h16-p10",t["family"]))


def write_table(path,rows):
    path.with_suffix(".json").write_text(json.dumps(rows,indent=2)+"\n")
    if rows:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with path.with_suffix(".csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def collect(root):
    root=Path(root);rows=[];stages=[];histories={}
    for task in manifest(root):
        folder=root/CAMPAIGN/"cases"/task["run_name"]
        if not (folder/"verification.json").exists():continue
        read=lambda name:json.loads((folder/name).read_text())
        verified=read("verification.json")
        if not verified["verified"]:continue
        s=read("summary.json");artifacts=read("artifacts.json")
        row=dict(family=task["family"],seed=task["seed"],run=task["run_name"],
            train_l2re=s["selected"]["primary/train_l2re"],validation_l2re=s["selected"]["primary/validation_l2re"],
            report_l2re=s["selected"]["primary/report_l2re"],deployed_scalars=s["deployed_scalars"],
            learned_parameters=s["deployed_parameters"],fixed_amplitudes=s["fixed_amplitudes"],
            retained_stages=s["retained_stages"],updates=s["new_updates"],
            training_seconds=s["new_training_seconds"],model=artifacts["model"],state=artifacts["state"])
        rows.append(row)
        stages.append(dict(family=row["family"],seed=row["seed"],stage=0,updates=0,
                           validation_l2re=s["baseline"]["primary/validation_l2re"]))
        updates=0;history=[]
        for record in s["stages"]:
            index=record["stage"];updates+=record["updates"]
            init=read(f"stage-{index}/initialization.json")
            stages.append(dict(family=row["family"],seed=row["seed"],stage=index,updates=updates,
                validation_l2re=record["selected"]["primary/validation_l2re"],
                report_l2re=record["selected"]["primary/report_l2re"],kept=record["kept"],
                scale=record["scale"],ssbroyden_status=record["ssbroyden"]["status"],
                resets=record["ssbroyden"]["resets"],
                **{k:v for k,v in init.items() if k.startswith(("energy_fraction_","nonconstant_energy_","normalized_","dc_energy_"))}))
            for phase in ("adam","ssbroyden"):
                with gzip.open(folder/f"stage-{index}"/phase/"history.jsonl.gz","rt") as f:
                    history.extend(json.loads(line) for line in f)
        histories[row["run"]]=history
    return rows,stages,histories


def statistics(rows):
    import numpy as np
    result=[]
    for family in sorted({r["family"] for r in rows}):
        values=[r for r in rows if r["family"]==family]
        record=dict(family=family,seeds=len(values),
            median_validation_l2re=float(np.median([r["validation_l2re"] for r in values])),
            min_validation_l2re=min(r["validation_l2re"] for r in values),
            max_validation_l2re=max(r["validation_l2re"] for r in values),
            median_report_l2re=float(np.median([r["report_l2re"] for r in values])))
        if family.startswith("spectrum"):
            control="tanh-w214-p2" if "f32" in family else "tanh-w113-p2"
            pairs=[(r,next((c for c in rows if c["family"]==control and c["seed"]==r["seed"]),None)) for r in values]
            if len(pairs)==3 and all(c for _,c in pairs):
                for metric in ("validation","report"):
                    key=metric+"_l2re"
                    record[metric+"_paired_wins"]=sum(r[key]<c[key] for r,c in pairs)
                    record[metric+"_median_ratio"]=float(np.median([r[key] for r,c in pairs])/np.median([c[key] for r,c in pairs]))
                record["recommend_width_sweep"]=(record["validation_paired_wins"]>=2 and record["validation_median_ratio"]<1
                    and record["report_paired_wins"]>=2 and record["report_median_ratio"]<1)
        result.append(record)
    return result


def analyze(root,publish=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root=Path(root);output=root/CAMPAIGN/"analysis";output.mkdir(parents=True,exist_ok=True)
    rows,stages,histories=collect(root);stats=statistics(rows)
    for name,data in (("per-seed-results",rows),("stages",stages),("seed-statistics",stats)):
        write_table(output/name,data)
    families=sorted({r["family"] for r in rows})
    colors=dict(zip(SEEDS,["#4477aa","#ee6677","#228833"]))
    fig,axes=plt.subplots(2,4,figsize=(14,6),sharex=True,sharey=True,layout="constrained")
    for ax,family in zip(axes.flat,families):
        for row in (r for r in rows if r["family"]==family):
            h=histories[row["run"]];h=h[::20]+h[-1:]
            for metric,style in (("train_l2re","--"),("validation_l2re","-")):
                ax.plot([r["new_updates"] for r in h],[r[metric] for r in h],style,
                        color=colors[row["seed"]],lw=1,alpha=.85)
        ax.set(title=family,yscale="log");ax.grid(alpha=.2)
    for ax in axes[-1]:ax.set_xlabel("Added Adam + SSBroyden updates")
    for ax in axes[:,0]:ax.set_ylabel("L2 relative error")
    fig.suptitle("Sine mixture · 3 seeds · solid: validation (8192), dashed: train (4096)")
    for suffix in ("png","pdf","svg"):fig.savefig(output/f"accuracy-vs-updates.{suffix}",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    palette=plt.get_cmap("tab10")
    for i,family in enumerate(families):
        for seed in SEEDS:
            values=[r for r in stages if r["family"]==family and r["seed"]==seed]
            axes[0].plot([r["stage"] for r in values],[r["validation_l2re"] for r in values],color=palette(i),alpha=.25,lw=1)
        med=[np.median([r["validation_l2re"] for r in stages if r["family"]==family and r["stage"]==stage]) for stage in range(4)]
        axes[0].plot(range(4),med,"o-",color=palette(i),label=family,lw=1.5,ms=3)
        values=[r for r in rows if r["family"]==family]
        axes[1].scatter([r["deployed_scalars"] for r in values],[r["validation_l2re"] for r in values],color=palette(i),s=24)
    axes[0].set(xlabel="Added correction stages",xticks=range(4),ylabel="Validation L2 relative error",yscale="log")
    axes[1].set(xlabel="Deployed FP64 scalars, including fixed values",yscale="log",ylabel="Validation L2 relative error")
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,ncol=2)
    for suffix in ("png","pdf","svg"):fig.savefig(output/f"stages-and-size.{suffix}",dpi=180)
    plt.close(fig)
    result=dict(verified=len(rows),expected=24,statistics=stats)
    if publish:
        import wandb
        with wandb.init(entity="hazy-research",project="precision-mlps-baselines",group=CAMPAIGN,
                        job_type="analysis",name="Spectrum diagnostic comparison",dir=str(output)) as run:
            run.summary.update(result)
            for name,data in (("per_seed",rows),("stages",stages),("statistics",stats)):
                keys=list(dict.fromkeys(k for r in data for k in r))
                run.log({name:wandb.Table(columns=keys,data=[[r.get(k) for k in keys] for r in data])})
            for p in output.glob("*.png"):run.log({p.stem:wandb.Image(str(p))})
            artifact=wandb.Artifact(CAMPAIGN,type="analysis")
            artifact.add_dir(str(output));uploaded=run.log_artifact(artifact);uploaded.wait()
            result.update(wandb_url=run.url,artifact=uploaded.qualified_name)
    (output/"status.json").write_text(json.dumps(result,indent=2)+"\n")
    return result
