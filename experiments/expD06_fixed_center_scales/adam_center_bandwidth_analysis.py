"""Reanalyze saved Adam runs: center-rate selection, geometry, and dictionary swaps."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.linalg import svd

from . import core, diagnostics, lr_sweep as sweep
from .lr_sweep_analysis import reference_refit
from .lr_sweep_run import write_csv, write_json

FACTORS = ("frozen", "h", "sqrt_h", "one")
SCOPES = {"moving": FACTORS[1:], "including_frozen": FACTORS}
FAMILIES = {
    "slope_acceleration": ((2,4),(3,5),(6,8),(7,9)),
    "readout_slowing": ((2,3),(4,5),(6,7),(8,9)),
    "reference_halos": ((2,6),(3,7),(4,8),(5,9)),
}


def select_centers(rows):
    profiles, effects, cross_seed = [], [], []
    for scope, factors in SCOPES.items():
        selected = {}
        for width, target, prescription in itertools.product(sweep.WIDTHS, sweep.TARGETS, sweep.PRESCRIPTIONS):
            name = prescription[0]
            candidates = [r for r in rows if (r["width"],r["target"],r["prescription"]) == (width,target,name)
                          and r["center_factor"] in factors]
            assert len(candidates) == len(factors)
            assert all(r["seeds_present"] == 2 and r["failed_seeds"] == 0 for r in candidates)
            best = min(candidates,key=lambda r:r["mean_tail_mse"])
            row = dict(scope=scope,row=sweep.PRESCRIPTIONS.index(prescription)+1,**best)
            profiles.append(row)
            selected[width,target,row["row"]] = row
            for selection_seed in (0,1):
                best_seed = min(candidates,key=lambda r:r[f"seed{selection_seed}_tail_mse"])
                cross_seed.append(dict(scope=scope,width=width,target=target,row=row["row"],
                    selection_seed=selection_seed,evaluation_seed=1-selection_seed,
                    center_factor=best_seed["center_factor"],
                    evaluation_mse=best_seed[f"seed{1-selection_seed}_tail_mse"]))
        for width,target,family in itertools.product(sweep.WIDTHS,sweep.TARGETS,FAMILIES):
            for left,right in FAMILIES[family]:
                a,b = selected[width,target,left],selected[width,target,right]
                ratios = [b[f"seed{s}_tail_mse"]/a[f"seed{s}_tail_mse"] for s in (0,1)]
                effects.append(dict(scope=scope,width=width,target=target,family=family,
                    from_row=left,to_row=right,from_center=a["center_factor"],to_center=b["center_factor"],
                    mean_ratio=b["mean_tail_mse"]/a["mean_tail_mse"],
                    seed0_ratio=ratios[0],seed1_ratio=ratios[1],
                    improves_both=max(ratios)<1,worsens_both=min(ratios)>1))
    winners = [min((r for r in profiles if (r["scope"],r["width"],r["target"]) == (scope,w,t)),
                   key=lambda r:r["mean_tail_mse"])
               for scope,w,t in itertools.product(SCOPES,sweep.WIDTHS,sweep.TARGETS)]
    return profiles,effects,winners,cross_seed


def load_state(folder):
    with (folder/"step_20000.pkl").open("rb") as stream:
        state = pickle.load(stream)
    with np.load(folder/"initial.npz") as initial:
        centers = initial["centers"].copy()
    assert np.all(state["step"] == sweep.STEPS) and not np.any(state["failed_at"])
    return state["params"],centers


def evaluate_spectrum(x, prediction, target):
    residual = prediction-target
    energy = np.abs(np.fft.rfft(residual)/len(residual))**2
    energy[1:-1] *= 2
    mse = float(np.mean(residual**2))
    np.testing.assert_allclose(energy.sum(),mse,rtol=1e-12,atol=1e-30)
    result = dict(endpoint_mse=mse,
        residual_energy_modes_0_to_9=float(energy[:10].sum()),
        residual_energy_modes_10_to_30=float(energy[10:31].sum()),
        residual_energy_modes_above_30=float(energy[31:].sum()))
    for frequency in (2,20):
        sine = np.sin(np.pi*frequency*x)
        result[f"sine_amplitude_mode_{frequency}"] = float(2*np.mean(prediction*sine))
        result[f"target_amplitude_mode_{frequency}"] = float(2*np.mean(target*sine))
    return result


def geometry_and_spectra(root,baseline,rows,output):
    geometry,spectra,spatial = [],[],{}
    folders = sorted({r["source_group"] for r in rows})
    x = diagnostics.midpoint_grid(32768)
    for name in folders:
        cases = [r for r in rows if r["source_group"] == name]
        source = baseline if cases[0]["reused"] else root
        params,initial_centers = load_state(source/name)
        for row in cases:
            i,h = row["row"]-1,row["h"]
            centers = params["centers"][i] if "centers" in params else initial_centers
            gamma,c = params["gamma"][i],params["c"][i]
            inside = np.sort(centers[(centers>-1)&(centers<1)])
            gaps = np.diff(np.r_[-1.,inside,1.])
            bandwidth = np.abs(h*gamma)
            np.testing.assert_allclose(np.median(bandwidth),row["median_abs_lambda"],rtol=1e-13)
            record = {k:row[k] for k in ("run_id","width","target","seed","row","center_factor",
                "tail_mse","final_midpoint_mse","refit_midpoint_mse","center_net_over_h_rms")}
            record.update(median_abs_lambda=float(np.median(bandwidth)),
                lambda_q10=float(np.quantile(bandwidth,.1)),lambda_q90=float(np.quantile(bandwidth,.9)),
                median_abs_gamma=float(np.median(np.abs(gamma))),
                max_domain_gap=float(gaps.max()),max_domain_gap_over_h=float(gaps.max()/h),
                domain_centers=int(len(inside)))
            geometry.append(record)
            if row["row"] != 4:
                continue
            y = sweep.target(x,row["target"],np)
            prediction = diagnostics.prediction(x,centers,c,gamma)
            spectral = evaluate_spectrum(x,prediction,y)
            np.testing.assert_allclose(spectral["endpoint_mse"],row["final_midpoint_mse"],rtol=1e-10,atol=1e-18)
            spectra.append({k:row[k] for k in ("run_id","width","target","seed","row","center_factor")} | spectral)
            if (row["width"],row["target"],row["seed"]) == (512,"mixed",0):
                factor = row["center_factor"]
                spatial.update({f"{factor}_residual":prediction-y,f"{factor}_centers":centers,
                    f"{factor}_lambda":bandwidth})
        print("Geometry",name,flush=True)
    np.savez_compressed(output/"mixed_spatial.npz",x=x,**spatial)
    return geometry,spectra


def dictionary_swaps(root):
    """Cross final slope/center vectors for row 4; solve readouts independently."""
    results = []
    for width,target,seed in itertools.product(sweep.WIDTHS,sweep.TARGETS,(0,1)):
        g = core.geometry(sweep.WIDTHS[width])
        x = np.linspace(-1,1,16*g.n+1)
        xe = diagnostics.midpoint_grid(32768)
        y,ye = sweep.target(x,target,np),sweep.target(xe,target,np)
        params,evidence = {},{}
        for factor in ("h","sqrt_h"):
            folder = root/f"W{width}_{target}_adam_s{seed}_centers_{factor}"
            params[factor] = load_state(folder)[0]
            saved = json.loads((folder/"analysis.json").read_text())
            run_id = next(r["run_id"] for r in saved["results"] if r["row"] == 4)
            evidence[factor] = next(r["final_refits"] for r in saved["refits"] if r["run_id"] == run_id)
        for slope_factor,center_factor in itertools.product(("h","sqrt_h"),repeat=2):
            if slope_factor == center_factor:
                refits = evidence[slope_factor]
            else:
                gamma,centers = params[slope_factor]["gamma"][3],params[center_factor]["centers"][3]
                phi = diagnostics.features(x,centers,gamma)
                decomposition = svd(phi*g.d/np.sqrt(len(x)),full_matrices=False,lapack_driver="gesdd")
                refits = [reference_refit(g,gamma,x,y,xe,ye,cutoff,decomposition,centers)
                          for cutoff in (1e-10,1e-12,1e-14)]
            for refit in refits:
                results.append(dict(width=width,target=target,seed=seed,row=4,
                    slopes_from_center_factor=slope_factor,centers_from_center_factor=center_factor,
                    reused_diagonal=slope_factor==center_factor,**refit))
        print("Dictionary swaps",width,target,seed,flush=True)
    return results


def initial_moment_diagnostic(root,baseline,rows):
    """Compare saved slope evolution with one gradient followed by zero gradients."""
    age = np.arange(1,2001)
    first = .1*.9**(age-1)/(1-.9**age)
    second = np.sqrt(.001*.999**(age-1)/(1-.999**age))
    impulse_sum = float(np.sum(first/second))
    results = []
    for name in sorted({r["source_group"] for r in rows}):
        cases = [r for r in rows if r["source_group"] == name and r["row"] in (2,3,4,5)]
        folder = (baseline if cases[0]["reused"] else root)/name
        with (folder/"step_00000.pkl").open("rb") as stream:
            initial = pickle.load(stream)
        final,_ = load_state(folder)
        monitors = json.loads((folder/"monitors.json").read_text())
        with np.load(folder/"trace.npz") as saved:
            trace = saved["values"]
        gradient = initial["gradient"]["gamma"][0]
        displacement = np.sum(first[:,None]*gradient[None,:]/
            (second[:,None]*np.abs(gradient[None,:])+sweep.EPSILON),axis=0)
        for row in cases:
            i,h,rate = row["row"]-1,row["h"],row["rate_gamma"]
            np.testing.assert_array_equal(gradient,initial["gradient"]["gamma"][i])
            first_delta = -h*rate*gradient/(np.abs(gradient)+sweep.EPSILON)
            np.testing.assert_allclose(np.sqrt(np.mean(first_delta**2)),trace[0,i,2],rtol=1e-12)
            predicted = initial["params"]["gamma"][i]-rate*displacement
            actual = final["gamma"][i]
            early = {step:next(r["abs_lambda_q50"] for r in monitors if
                r["step"] == step and r["prescription"] == row["prescription"]) for step in (200,1000)}
            results.append({k:row[k] for k in ("run_id","width","target","seed","row","center_factor")} |
                dict(physical_slope_rate=rate,zero_epsilon_impulse_sum=impulse_sum,
                    ideal_impulse_abs_lambda=h*rate*impulse_sum,
                    physical_epsilon_impulse_median_abs_lambda=float(np.median(np.abs(h*predicted))),
                    median_abs_lambda_200=early[200],median_abs_lambda_1000=early[1000],
                    median_abs_lambda_20000=row["median_abs_lambda"],
                    final_gamma_relative_rms_error_to_impulse=float(np.linalg.norm(actual-predicted)/np.linalg.norm(predicted)),
                    gradient_rms_after_first_over_initial=float(trace[1,i,5]/trace[0,i,5]),
                    tail_gradient_gamma_rms=float(trace[-2000:,i,5].mean()),
                    tail_epsilon_gamma_fraction=float(trace[-2000:,i,9].mean())))
    return results


def plot(output,profiles,geometry,swaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.grid":True,"grid.alpha":.2})
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    fig,axes = plt.subplots(1,3,figsize=(13,4.5))
    for ax,target in zip(axes,sweep.TARGETS):
        for row,color,style,label in ((2,"C0","--","A=√h, B=1/h"),(3,"C1","--","A=h, B=1/h"),
                                      (4,"C0","-","A=√h, B=1/h²"),(5,"C1","-","A=h, B=1/h²")):
            values = [next(r for r in profiles if (r["scope"],r["width"],r["target"],r["row"]) ==
                           ("moving",w,target,row)) for w in sweep.WIDTHS]
            ax.semilogy(list(sweep.WIDTHS),[r["mean_tail_mse"] for r in values],style,marker="o",color=color,label=label)
            ax.fill_between(list(sweep.WIDTHS),[min(r["seed0_tail_mse"],r["seed1_tail_mse"]) for r in values],
                            [max(r["seed0_tail_mse"],r["seed1_tail_mse"]) for r in values],color=color,alpha=.1)
        ax.set(title=target,xlabel="Total width W",xticks=list(sweep.WIDTHS),ylabel="Final-window MSE")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4)
    fig.suptitle("Adam: choose the best moving-center rate for each prescription (two-seed mean)")
    fig.tight_layout(rect=(0,.09,1,.95))
    fig.savefig(figures/"profiled_readout.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(3,3,figsize=(12,9),sharex=True,sharey="row")
    for col,target in enumerate(sweep.TARGETS):
        for ri,(metric,label) in enumerate((("tail_mse","Final-window MSE"),("median_abs_lambda","Median |hγ|"),
                                           ("max_domain_gap_over_h","Largest domain gap / h"))):
            for seed in (0,1):
                values = [next(r[metric] for r in geometry if (r["width"],r["target"],r["row"],r["seed"],r["center_factor"])
                               == (512,target,4,seed,f)) for f in FACTORS]
                axes[ri,col].plot(range(4),values,marker="o",label=f"Seed {seed}")
            axes[ri,col].set_ylabel(label)
            if ri == 0:
                axes[ri,col].set_yscale("log")
                axes[ri,col].set_title(target)
            if ri == 2:
                axes[ri,col].set(xticks=range(4),xticklabels=("0","h","√h","1"),xlabel="Center factor C")
    axes[0,0].legend()
    fig.suptitle("Adam, W=512, A=√h and B=1/h²: similar slopes, different center coverage")
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(figures/"bandwidth_and_gaps.png",dpi=170)
    plt.close(fig)
    with np.load(output/"mixed_spatial.npz") as data:
        fig,axes = plt.subplots(2,3,figsize=(13,6),sharex=True,sharey="row")
        for col,factor in enumerate(FACTORS[1:]):
            axes[0,col].semilogy(data["x"],np.maximum(np.abs(data[f"{factor}_residual"]),1e-16),linewidth=.7)
            axes[0,col].set(title=f"C={dict(h='h',sqrt_h='√h',one='1')[factor]}",
                            ylabel="Absolute endpoint error",ylim=(1e-7,.2))
            axes[1,col].scatter(data[f"{factor}_centers"],data[f"{factor}_lambda"],s=6,alpha=.55)
            axes[1,col].set(xlabel="Position x",ylabel="Neuron |hγ|",xlim=(-1,1))
        fig.suptitle("Mixed target, Adam W=512, row 4, seed 0: error and neuron locations")
        fig.tight_layout(rect=(0,0,1,.95))
        fig.savefig(figures/"mixed_spatial.png",dpi=170)
        plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4))
    for ax,width in zip(axes,sweep.WIDTHS):
        values = np.empty((2,2))
        for i,cf in enumerate(("h","sqrt_h")):
            for j,sf in enumerate(("h","sqrt_h")):
                selected = [r["midpoint_mse"] for r in swaps if (r["width"],r["target"],r["cutoff"],
                    r["centers_from_center_factor"],r["slopes_from_center_factor"]) == (width,"mixed",1e-12,cf,sf)]
                assert len(selected) == 2
                values[i,j] = np.mean(selected)
        ax.imshow(np.log10(values),vmin=-8,vmax=-3,cmap="viridis")
        for i,j in itertools.product(range(2),repeat=2):
            ax.text(j,i,f"{values[i,j]:.2e}",ha="center",va="center",
                    color="black" if np.log10(values[i,j]) > -5.5 else "white",fontsize=12)
        ax.set(title=f"W={width}",xticks=(0,1),xticklabels=("C=h","C=√h"),yticks=(0,1),
               yticklabels=("C=h","C=√h"),xlabel="Source of slopes",ylabel="Source of centers")
        ax.grid(False)
    fig.suptitle("Mixed target, row 4: detached refit midpoint MSE after swapping final geometry\nTwo-seed means; relative SVD cutoff 10⁻¹²")
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(figures/"dictionary_swaps.png",dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parent = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales")
    parser.add_argument("--root",type=Path,default=parent/"center_wiggle_20k/center-wiggle-20k-v1")
    parser.add_argument("--baseline",type=Path,default=parent/"lr_sweep_20k/xavier-20k-v1")
    parser.add_argument("--output",type=Path,default=parent/"center_wiggle_20k/adam_center_analysis")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows = [r for r in json.loads((args.root/"summary.json").read_text()) if r["optimizer"] == "adam"]
    means = [r for r in json.loads((args.root/"two_seed_summary.json").read_text()) if r["optimizer"] == "adam"]
    assert len(rows) == 648 and len(means) == 324 and all(r["status"] == "complete" for r in rows)
    profiles,effects,winners,cross_seed = select_centers(means)
    for name,data in (("profiled_scores",profiles),("profiled_effects",effects),("winners",winners),("cross_seed",cross_seed)):
        write_json(args.output/f"{name}.json",data)
        write_csv(args.output/f"{name}.csv",data)
    geometry,spectra = geometry_and_spectra(args.root,args.baseline,rows,args.output)
    swaps = dictionary_swaps(args.root)
    moment_diagnostic = initial_moment_diagnostic(args.root,args.baseline,rows)
    for name,data in (("geometry",geometry),("spectra",spectra),("dictionary_swaps",swaps),
                      ("initial_moment_diagnostic",moment_diagnostic)):
        write_json(args.output/f"{name}.json",data)
        write_csv(args.output/f"{name}.csv",data)
    plot(args.output,profiles,geometry,swaps)
    write_json(args.output/"analysis_status.json",dict(complete=True,adam_outcomes=len(rows),
        profiled_scores=len(profiles),geometry_cases=len(geometry),spectral_cases=len(spectra),
        new_dictionary_swaps=36,swap_refit_records=len(swaps),midpoint_points=32768,
        initial_moment_cases=len(moment_diagnostic),
        common_center_selection="Two-seed arithmetic mean, separately for each width/target/prescription",
        checks=["Complete paired outcomes","Endpoint MSE reconstruction","Median bandwidth reconstruction",
                "Parseval energy identity","Initial physical slope step reconstruction"]))


if __name__ == "__main__":
    main()
