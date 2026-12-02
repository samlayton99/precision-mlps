"""Summarize frozen-state Adam checks and plot one waveform beside the frequency sweep."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from experiments.expD34_readout_race.adam_slope_force_probe import adam_direction
from .adam_joint import MODES, ROOT
from .adam_response import OUTPUT
from .checkpoints import SINE_K


def read(name):
    with (OUTPUT/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def counts(rows):
    sine, rest, net = (values(rows, k) for k in ("sine_sign", "rest_sign", "net_sign"))
    opposing = (sine > 0) & (rest < 0)
    b = values(rows, "amplitude")
    result = dict(n=len(rows), underfit=int(((b>0)&(b<1)).sum()), median_amplitude=float(np.median(b)),
                  sine_helps=int((sine>0).sum()), opposed=int(opposing.sum()),
                  reversed=int((opposing&(net<0)).sum()), net_helps=int((net>0).sum()))
    if rows[0].get("finite_sine_decrease"):
        result.update(finite_sine_helps=int((values(rows,"finite_sine_decrease")>0).sum()),
                      finite_net_helps=int((values(rows,"finite_loss_decrease")>0).sum()))
    return result


def signs(states):
    actual = values(states, "rms_change")>0
    raw = values(states, "raw_outward")>0
    current = values(states, "current_gradient_radial")>0
    result = dict(n=len(states), outward=int(actual.sum()), raw_correct=int((raw==actual).sum()),
                  raw_correct_contractions=int((~raw & ~actual).sum()),
                  preconditioned_correct=int((current==actual).sum()))
    if states[0]["next_1k_rms_change"]:
        later = values(states, "next_1k_rms_change")>0
        result.update(outward_1k=int(later.sum()), raw_correct_1k=int((raw==later).sum()),
                      step_correct_1k=int((actual==later).sum()))
    return result


def chord(rows, finite):
    prefix = "finite_" if finite else ""
    exact, line = (values(rows, prefix+k) for k in ("db", "chord_db"))
    measured, predicted = (values(rows, prefix+k) for k in ("db_sign", "chord_sign"))
    resolved = (measured!=0)&(predicted!=0)
    assert np.all(exact!=0)
    errors = 100*abs((line-exact)/exact)
    return dict(n=len(rows), positive=int((measured>0).sum()),
                correct=int((resolved&(measured==predicted)).sum()), unresolved=int((~resolved).sum()),
                pct_error_quartiles=np.quantile(errors,[.25,.5,.75]).tolist(), pct_error_max=max(errors))


def growth_ranks(states):
    manifest = json.loads((ROOT/"adam/manifest.json").read_text())
    previous = {}
    for offset in (0,16,32,48):
        with np.load(ROOT/"adam"/f"batch_{offset:04d}"/"step_0200000.npz") as data:
            slopes, ages = data["hist_gamma"], data["hist_step"]
        for i,c in enumerate(manifest["cases"][offset:offset+16]):
            for age in (30000,50000,100000):
                j, = np.flatnonzero(ages==age)
                assert ages[j-1] == age-1000
                previous[c["target"],c["eta"],age] = slopes[j,i]-slopes[j-1,i]
    rows = []
    for eta in (.0001,.001):
        for age in (30000,50000,100000):
            group = [s for s in states if (float(s["eta"]),int(s["step"]))==(eta,age)]
            assert len({s["target"] for s in group})==len(group)==32
            raw = values(group,"raw_outward")/(196*values(group,"rms_slope"))
            recent = [previous[s["target"],eta,age] for s in group]
            future = values(group,"next_1k_rms_change")
            rows.append(dict(eta=eta,step=age,targets=len(group),
                        raw_to_next_1k=spearmanr(raw,future).statistic,
                        actual_step_to_next_1k=spearmanr(values(group,"rms_change"),future).statistic,
                        prior_1k_to_next_1k=spearmanr(recent,future).statistic))
    return rows


def summarize(states, directions, modes, fixed):
    result = {}
    for label, flag in (("in_training", "True"), ("at_horizon", "False")):
        s, d, m, f = ([r for r in table if r["within_horizon"]==flag]
                      for table in (states, directions, modes, fixed))
        transfer, pure = {}, {}
        for direction in ("uniform_bias", "uniform_center", "adam_slopes", "adam_full"):
            finite = direction.startswith("adam")
            rows = [r for r in m if r["direction"]==direction]
            transfer[direction] = {str(k): chord(
                [r for r in rows if r["target"] not in SINE_K and int(r["mode"])==k], finite)
                for k in MODES}
            pure[direction] = {}
            for name, k in SINE_K.items():
                selected = [r for r in d if r["target"]==name and r["direction"]==direction]
                projections = [r for r in rows if r["target"]==name and int(r["mode"])==k]
                pure[direction][name] = dict(**counts(selected), endpoints=chord(projections, finite))
        result[label] = dict(joint_rms=dict(all=signs(s), **{
            str(eta):signs([r for r in s if float(r["eta"])==eta]) for eta in (.0001,.001)}),
            fixed_sine={dr:counts([r for r in f if r["direction"]==dr])
                        for dr in ("uniform_center", "adam_slopes", "adam_full")},
            pure_sines=pure, other_targets=transfer)
    return result


def plot(result, modes):
    # One illustrative state: higher of the two frequencies, lower rate, middle interior age.
    target, rate, step = "sine64", .0001, 50000
    manifest = json.loads((ROOT/"adam/manifest.json").read_text())
    idx, = [i for i,c in enumerate(manifest["cases"][:64]) if (c["target"],c["eta"])==(target,rate)]
    with np.load(ROOT/"gd/inputs.npz") as data:
        x = data["x"]
    with np.load(ROOT/"adam"/f"batch_{idx//16*16:04d}"/f"step_{step:07d}.npz") as saved:
        p,g,m,v = (saved["state_"+key][idx%16] for key in ("p","g","m","v"))
    applied, _ = adam_direction(g,m,v,step,manifest)
    xx = np.r_[x, -1., 1.]
    def predict(params):
        gamma,bias,readout = params[:-1].reshape(3,-1)
        return np.tanh(xx[:,None]*gamma+bias) @ readout + params[-1]
    change = predict(p-rate*applied)-predict(p)
    line = np.interp(x,[-1,1],change[-2:])
    record, = [r for r in modes if (r["target"],float(r["eta"]),int(r["step"]),r["direction"],int(r["mode"]))
               ==(target,rate,step,"adam_full",64)]
    sine = np.sqrt(2)*np.sin(64*np.pi*x)
    np.testing.assert_allclose([np.mean(change[:-2]*sine),np.mean(line*sine)],
                               [float(record["finite_db"]),float(record["finite_chord_db"])],atol=2e-15)

    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig,(left,right) = plt.subplots(1,2,figsize=(9.2,3.65),layout="constrained")
    left.plot(x,1e4*change[:-2],color="#176c83",lw=2,label="Full Adam step")
    left.plot(x,1e4*line,color="#c06136",ls="--",lw=1.8,label="Line between endpoints")
    left.set(title="One step on the 64-cycle target", xlabel="Input", ylabel=r"Output change ($10^{-4}$)")
    left.set_xlim(-1,1)
    left.legend(frameon=False,fontsize=9)
    transfer = result["in_training"]["other_targets"]
    for dr,color,marker,label in (("uniform_bias","#696a8e","^","Uniform steepening"),
                                  ("adam_slopes","#c06136","s","Adam slopes only"),
                                  ("adam_full","#176c83","o","Full Adam step")):
        medians = [transfer[dr][str(k)]["pct_error_quartiles"][1] for k in MODES]
        right.plot(range(4),medians,marker=marker,color=color,label=label,lw=1.8)
    right.set(yscale="log",xticks=range(4),xticklabels=MODES,xlabel="Sine cycles across the interval",
              ylabel="Median relative error (%)",title="Endpoint prediction on 29 other targets")
    right.set_yticks([.01,.1,1,10,100],labels=["0.01","0.1","1","10","100"])
    right.legend(frameon=False,fontsize=8.5)
    for ax in (left,right):
        ax.grid(axis="y",alpha=.18)
    fig.savefig(OUTPUT/"adam_endpoint_response.png",dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    states, dirs, modes, fixed = (read(k) for k in ("joint_states","joint_directions","joint_modes","fixed_sine"))
    result = summarize(states, dirs, modes, fixed)
    result["growth_ranks"] = growth_ranks(states)
    (OUTPUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    plot(result,modes)
