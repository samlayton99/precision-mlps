"""Paired two-seed comparisons and center-motion evidence; no report generation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
from pathlib import Path

import numpy as np

from . import core, lr_sweep as sweep
from .lr_sweep_analysis import analyze_group
from .lr_sweep_run import center_diagnostics, group_name, write_csv, write_json

FACTORS = tuple(sweep.CENTER_POWERS)
KEYS = ("width", "target", "optimizer", "prescription", "center_factor")


def load_group(folder, reused):
    configuration = json.loads((folder/"configuration.json").read_text())
    if not (folder/"analysis.json").exists():
        if reused:
            raise ValueError("Reused baseline must have its original analysis")
        analyze_group(folder)
    evidence = json.loads((folder/"analysis.json").read_text())
    if evidence["source_sha256"] != configuration["source_sha256"]:
        raise ValueError(f"Analysis/source mismatch: {folder}")
    results = []
    for original in evidence["results"]:
        row = {"center_factor":"frozen", "rate_center":0., **original}
        if reused:
            if row["seed"] != 0 or row["center_factor"] != "frozen" or row["status"] != "complete":
                raise ValueError("Only complete frozen seed-0 outcomes may be reused")
            g = core.geometry(row["n"])
            row.update(center_diagnostics(g, g.centers), center_path_over_h=0.)
        row.update(reused=reused, source_campaign=folder.parent.name, source_group=folder.name,
                   source_sha256=evidence["source_sha256"])
        results.append(row)
    return results


def comparisons(rows):
    indexed = {tuple(r[k] for k in KEYS)+(r["seed"],):r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate outcomes")
    aggregates = []
    for key in sorted({tuple(r[k] for k in KEYS) for r in rows}):
        pair = [indexed.get(key+(seed,)) for seed in (0,1)]
        scores = [r["tail_mse"] if r and r["status"] == "complete" else None for r in pair]
        aggregates.append(dict(zip(KEYS,key)) | dict(seed0_tail_mse=scores[0], seed1_tail_mse=scores[1],
            mean_tail_mse=float(np.mean(scores)) if all(s is not None for s in scores) else None,
            seeds_present=sum(r is not None for r in pair),
            failed_seeds=sum(r is not None and r["status"] != "complete" for r in pair)))
    paired = []
    for r in rows:
        if r["center_factor"] == "frozen":
            continue
        key = tuple(r[k] if k != "center_factor" else "frozen" for k in KEYS)+(r["seed"],)
        base = indexed.get(key)
        score = r["tail_mse"] if r["status"] == "complete" else None
        baseline = base["tail_mse"] if base and base["status"] == "complete" else None
        paired.append({k:r[k] for k in (*KEYS,"seed","run_id")} | dict(
            moving_tail_mse=score, frozen_tail_mse=baseline,
            tail_ratio_to_frozen=score/baseline if score is not None and baseline is not None and baseline > 0 else None,
            center_net_over_h_rms=r["center_net_over_h_rms"],
            center_max_displacement_over_h=r["center_max_displacement_over_h"]))
    effects = []
    families = {
        "slope_acceleration": ((2,4),(3,5),(6,8),(7,9)),
        "readout_slowing": ((2,3),(4,5),(6,7),(8,9)),
        "reference_halos": ((2,6),(3,7),(4,8),(5,9)),
    }
    for width,target,optimizer,factor in itertools.product(sweep.WIDTHS,sweep.TARGETS,sweep.BASE,FACTORS):
        for family, pairs in families.items():
            for left,right in pairs:
                ratios = []
                for seed in (0,1):
                    a = indexed.get((width,target,optimizer,sweep.PRESCRIPTIONS[left-1][0],factor,seed))
                    b = indexed.get((width,target,optimizer,sweep.PRESCRIPTIONS[right-1][0],factor,seed))
                    valid = a and b and a["status"] == b["status"] == "complete" and a["tail_mse"] > 0
                    ratios.append(b["tail_mse"]/a["tail_mse"] if valid else None)
                valid = all(r is not None for r in ratios)
                effects.append(dict(width=width,target=target,optimizer=optimizer,center_factor=factor,
                    family=family,from_row=left,to_row=right,seed0_ratio=ratios[0],seed1_ratio=ratios[1],
                    improves_both=all(r < 1 for r in ratios) if valid else None,
                    worsens_both=all(r > 1 for r in ratios) if valid else None))
    return aggregates,paired,effects


def plot(root, baseline, rows, aggregates, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.grid":True,"grid.alpha":.2})
    output = root/"figures"
    output.mkdir(exist_ok=True)
    index = {tuple(r[k] for k in KEYS):r for r in aggregates}
    groups = list(itertools.product(sweep.TARGETS,sweep.WIDTHS))
    colors = plt.get_cmap("tab10").colors
    for optimizer in sweep.BASE:
        fig,axes = plt.subplots(1,3,figsize=(16,6),sharey=True)
        for ax,factor in zip(axes,FACTORS[1:]):
            matrix = np.full((9,9),np.nan)
            for i,(prescription,_,_) in enumerate(sweep.PRESCRIPTIONS):
                for j,(target,width) in enumerate(groups):
                    current = index.get((width,target,optimizer,prescription,factor),{})
                    base = index.get((width,target,optimizer,prescription,"frozen"),{})
                    a,b = current.get("mean_tail_mse"),base.get("mean_tail_mse")
                    if a is not None and b is not None and a > 0 and b > 0:
                        matrix[i,j] = np.log10(a/b)
            displayed = ax.imshow(matrix,cmap="RdBu_r",vmin=-3,vmax=3,aspect="auto")
            ax.set(title=f"Center factor: {factor}",xticks=range(9),
                   xticklabels=[f"{t} {w}" for t,w in groups],yticks=range(9),
                   yticklabels=[p[0] for p in sweep.PRESCRIPTIONS])
            ax.tick_params(axis="x",labelrotation=60)
            ax.grid(False)
        fig.suptitle(f"{optimizer.upper()}: moving / frozen final-window MSE, two-seed arithmetic means")
        fig.tight_layout(rect=(0,0,.92,.95))
        bar = fig.colorbar(displayed,cax=fig.add_axes((.935,.25,.012,.5)),extend="both")
        bar.set_label("log10 MSE ratio (color saturates at ±3)")
        fig.savefig(output/f"{optimizer}_center_effect.png",dpi=170)
        plt.close(fig)
        for factor in FACTORS:
            if not any(r["optimizer"] == optimizer and r["center_factor"] == factor
                       and r["mean_tail_mse"] is not None for r in aggregates):
                continue
            fig,axes = plt.subplots(3,3,figsize=(15,10),sharex=True)
            for ri,target in enumerate(sweep.TARGETS):
                for ci,width in enumerate(sweep.WIDTHS):
                    ax = axes[ri,ci]
                    traces = []
                    for seed in (0,1):
                        source = baseline if seed == 0 and factor == "frozen" else root
                        folder = source/group_name(width,target,optimizer,seed,factor)
                        status = folder/"status.json"
                        if status.exists() and json.loads(status.read_text())["step"] == sweep.STEPS:
                            with np.load(folder/"trace.npz") as data:
                                traces.append(data["values"][:,:,0].reshape(20,1000,9).mean(axis=1))
                    if len(traces) == 2:
                        for i,(name,_,_) in enumerate(sweep.PRESCRIPTIONS):
                            values = np.stack(traces)[:,:,i]
                            steps = np.arange(1,21)*1000
                            ax.semilogy(steps,values.mean(axis=0),label=name,color=colors[i])
                            ax.fill_between(steps,values.min(axis=0),values.max(axis=0),color=colors[i],alpha=.12)
                    ax.set_title(f"{target}, W={width}")
                    ax.set_ylabel("MSE (1k window; mean and seed range)")
                    if ri == 2:
                        ax.set_xlabel("Updates")
            handles,labels = axes[0,0].get_legend_handles_labels()
            fig.legend(handles,labels,loc="lower center",ncol=5,fontsize=8)
            fig.suptitle(f"{optimizer.upper()}, center factor {factor}, seeds 0 and 1")
            fig.tight_layout(rect=(0,.065,1,.965))
            fig.savefig(output/f"{optimizer}_{factor}_convergence.png",dpi=170)
            plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,optimizer in zip(axes,sweep.BASE):
        count = 0
        for factor,marker in zip(FACTORS[1:],("o","s","^")):
            selected = [r for r in paired if r["optimizer"] == optimizer and r["center_factor"] == factor
                        and r["tail_ratio_to_frozen"] is not None and r["center_net_over_h_rms"] > 0]
            ax.scatter([r["center_net_over_h_rms"] for r in selected],
                       [r["tail_ratio_to_frozen"] for r in selected],label=factor,marker=marker,alpha=.45,s=15)
            count += len(selected)
        if not count:
            ax.text(.5,.5,"No completed moving-center pairs",ha="center",transform=ax.transAxes)
            ax.set_axis_off()
            continue
        ax.axhline(1,color="black",linewidth=.8)
        ax.set(xscale="log",yscale="log",title=optimizer.upper(),xlabel="RMS center displacement / h",
               ylabel="Moving / paired frozen final-window MSE")
        ax.legend(title="Center factor")
    fig.tight_layout()
    fig.savefig(output/"motion_vs_accuracy.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    for ax,optimizer in zip(axes,sweep.BASE):
        for factor,marker in zip(FACTORS,("o","s","^","D")):
            selected = [r for r in rows if r["optimizer"] == optimizer and r["center_factor"] == factor
                        and r["status"] == "complete"]
            ax.scatter([r["refit_midpoint_mse"] for r in selected],
                       [r["final_midpoint_mse"] for r in selected],label=factor,marker=marker,alpha=.4,s=15)
        ax.set(xscale="log",yscale="log",title=optimizer.upper(),xlabel="Detached refit midpoint MSE",
               ylabel="Executed endpoint midpoint MSE")
        ax.legend(title="Center factor")
    fig.tight_layout()
    fig.savefig(output/"executed_vs_refit.png",dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    jobs = []
    for w,t,o,s,f in itertools.product(sweep.WIDTHS,sweep.TARGETS,sweep.BASE,(0,1),FACTORS):
        reused = s == 0 and f == "frozen"
        folder = (args.baseline if reused else args.root)/group_name(w,t,o,s,f)
        status = folder/"status.json"
        complete = status.exists() and json.loads(status.read_text())["step"] == sweep.STEPS
        if not complete:
            if args.partial:
                continue
            raise ValueError(f"Incomplete group: {folder}")
        jobs.append((folder,reused))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(load_group,*job):job[0] for job in jobs}
        for future in as_completed(pending):
            rows.extend(future.result())
            print(f"Analyzed {pending[future].name}",flush=True)
    rows.sort(key=lambda r:r["run_id"])
    expected = {r["run_id"]:r for r in sweep.manifest((0,1),FACTORS)}
    if not args.partial and {r["run_id"] for r in rows} != set(expected):
        raise ValueError("Expected all 1,296 outcomes")
    for row in rows:
        if any(row[key] != value for key,value in expected[row["run_id"]].items()):
            raise ValueError(f"Manifest mismatch: {row['run_id']}")
    aggregates,paired,effects = comparisons(rows)
    for name,data in (("summary",rows),("two_seed_summary",aggregates),
                      ("paired_centers",paired),("prescription_effects",effects)):
        write_json(args.root/f"{name}.json",data)
        if data:
            write_csv(args.root/f"{name}.csv",data)
    write_json(args.root/"analysis_status.json",dict(expected_cases=1296,analyzed_cases=len(rows),
        reused_cases=sum(r["reused"] for r in rows),failed_cases=sum(r["status"] != "complete" for r in rows),
        complete=len(rows) == 1296))
    plot(args.root,args.baseline,rows,aggregates,paired)


if __name__ == "__main__":
    main()
