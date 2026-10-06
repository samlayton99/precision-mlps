"""Fixed-rate, 16-target physical-Adam experiment; no live readout refits."""
from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import base_lr_100k as base, core, lr_sweep as sweep, lr_sweep_run as old
from . import phase_space_100k as prior

RUN = "function-sweep-100k-v1"
STEPS, CHUNK, BASE_LR = 100_000, 200, .001
REFIT_STEPS = prior.REFIT_STEPS
SETTINGS = (("A", "h_inv_h", "sqrt_h"), ("C", "sqrt_h_inv_h", "sqrt_h"))
TARGETS = ("sine", "sine_4", "sine_16", "mixed", "two_sine_equal",
           "three_sine", "five_sine", "five_sine_decay", "five_sine_phase",
           "quadratic", "runge", "runge_local", "chirp", "wavepacket", "tanh_step", "cusp")
FREQUENCIES = {"sine": (1,), "sine_4": (4,), "sine_16": (16,), "mixed": (1, 10),
    "two_sine_equal": (1, 10), "three_sine": (1, 4, 16),
    **{name: (1, 2, 4, 8, 16) for name in ("five_sine", "five_sine_decay", "five_sine_phase")}}
# Continuous RMS on [-1,1], without subtracting the mean. The two quadrature
# constants are independently checked in tests; they never depend on sample grid.
RAW_RMS = {"sine": np.sqrt(.5), "sine_4": np.sqrt(.5), "sine_16": np.sqrt(.5),
    "mixed": np.sqrt(.505), "two_sine_equal": 1., "three_sine": np.sqrt(1.5),
    "five_sine": np.sqrt(2.5), "five_sine_decay": np.sqrt(sum(1/k**2 for k in (1,2,4,8,16))/2),
    "five_sine_phase": np.sqrt(2.5), "quadratic": 1/np.sqrt(5),
    "runge": np.sqrt(1/52+np.arctan(5)/10),
    "runge_local": np.sqrt(((14/(1+14**2)+np.arctan(14))
                              -(-26/(1+26**2)+np.arctan(-26)))/80),
    "chirp": .7105352648813014, "wavepacket": .21679317366866346,
    "tanh_step": np.sqrt(1-(np.tanh(16)-np.tanh(-24))/40), "cusp": np.sqrt(19/48)}
FORMULAS = dict(zip(TARGETS, (
    "sin(2*pi*x)", "sin(8*pi*x)", "sin(32*pi*x)", "sin(2*pi*x)+0.1*sin(20*pi*x)",
    "sin(2*pi*x)+sin(20*pi*x)", "sum sin(2*pi*k*x), k=1,4,16",
    "sum sin(2*pi*k*x), k=1,2,4,8,16", "sum sin(2*pi*k*x)/k, k=1,2,4,8,16",
    "sum sin(2*pi*2**j*x+j*pi/7), j=0..4", "x**2", "1/(1+25*x*x)",
    "1/(1+400*(x-0.3)**2)", "sin(2*pi*(8.5*x+3.75*x*x))",
    "exp(-((x-0.35)/0.15)**2)*sin(32*pi*x)", "tanh(20*(x-0.2))", "abs(x-0.25)")))


def target(x, name, xp=jnp):
    # Preserve the exact historical operation order for every imported target.
    if name in ("runge", "mixed", "three_sine", "five_sine"):
        return prior.target(x, name, xp)
    if name in ("sine", "quadratic"):
        return core.target(x, name, xp)
    if name not in TARGETS:
        raise ValueError(f"Unknown target: {name}")
    if name in FREQUENCIES:
        frequencies = FREQUENCIES[name]
        raw = sum((1/k if name == "five_sine_decay" else 1)*xp.sin(
            2*np.pi*k*x+(j*np.pi/7 if name == "five_sine_phase" else 0))
            for j,k in enumerate(frequencies))
    elif name == "runge_local":
        raw = 1/(1+400*(x-.3)**2)
    elif name == "chirp":
        raw = xp.sin(2*np.pi*(8.5*x+3.75*x*x))
    elif name == "wavepacket":
        raw = xp.exp(-((x-.35)/.15)**2)*xp.sin(32*np.pi*x)
    elif name == "tanh_step":
        raw = xp.tanh(20*(x-.2))
    else:
        raw = xp.abs(x-.25)
    return raw/RAW_RMS[name]


def setup(name, seed, samples_per_cell=16):
    g = core.geometry(467)
    c, gamma = core.initial_physical(g, seed, "xavier_a_reference")
    params = dict(c=jnp.asarray(c), gamma=jnp.asarray(gamma), centers=jnp.asarray(g.centers))
    x = jnp.linspace(-1., 1., samples_per_cell*g.n+1)
    return g, params, x, target(x, name)


def group_name(name, seed, completed=False):
    return f"W512_{name}_adam_s{seed}" + ("_imported" if completed else "")


def manifest():
    templates = {r["setting"]: r for r in base.manifest()
                 if (r["target"],r["seed"],r["base_lr"]) == ("mixed",0,BASE_LR)}
    rows = []
    for name,seed,(setting,_,_) in itertools.product(TARGETS,(0,1),SETTINGS):
        if name in base.TARGETS:
            start, origin = STEPS, base.RUN
            source = base.group_name(name,seed,BASE_LR,reused=setting=="A")
        elif name == "three_sine" and setting == "A":
            start, origin, source = STEPS, prior.RUN, prior.group_name(name,seed)
        elif name == "sine":
            start, origin = 20000, prior.ORIGIN
            source = old.group_name(512,name,"adam",seed,"sqrt_h")
        else:
            start, origin, source = 0, "", ""
        group = group_name(name,seed,start==STEPS)
        rows.append({**templates[setting], "run_id": f"{group}_{setting}", "group": group,
            "target": name, "seed": seed, "resume_from": start,
            "origin_run": origin, "origin_group": source})
    return rows


def import_cases(rows, folder, origins, params, samples_per_cell):
    """Select by physical identity and copy every leaf, checkpoint and trace."""
    states, traces, records, lineage, sources = [], [], [], [], []
    keys = ("target", "seed", "width", "optimizer", "prescription", "center_factor",
        "initialization", "rate_c_ordinary", "rate_c_min", "rate_c_max", "rate_bias",
        "rate_gamma", "rate_center", "epsilon", "placement", "schedule", "dtype")
    for row in rows:
        source = Path(origins[row["origin_run"]])/row["origin_group"]
        cfg = json.loads((source/"configuration.json").read_text())
        if cfg["source_sha256"] != old.source_hash() or cfg["samples_per_cell"] != samples_per_cell:
            raise ValueError("Historical numerical source or grid differs")
        indices = [i for i,candidate in enumerate(cfg["cases"])
                   if all(candidate[k] == row[k] for k in keys)]
        if len(indices) != 1:
            raise ValueError(f"No unique matching historical case for {row['run_id']}")
        index = indices[0]
        with np.load(source/"initial.npz") as initial:
            for key,value in params.items():
                np.testing.assert_array_equal(initial[key],np.asarray(value))
        saved = prior.read_pickle(source/"latest.pkl")
        state = base.selected(saved["state"],index)
        if int(state["step"]) != row["resume_from"] or int(state["failed_at"]):
            raise ValueError("Historical case is not finite at the required age")
        trace = np.concatenate(saved["histories"])[:,index,:]
        if trace.shape != (row["resume_from"],len(sweep.TRACE+sweep.CENTER_TRACE)):
            raise ValueError("Historical trace is incomplete")
        with np.load(source/"trace.npz") as archive:
            np.testing.assert_array_equal(trace,archive["values"][:,index,:])
        states.append(state)
        traces.append(trace)
        records.extend({**r,"run_id":row["run_id"]} for r in saved["monitors"]
                       if (r["run_id"] == cfg["cases"][index]["run_id"] if "run_id" in r
                           else r["prescription"] == row["prescription"]))
        digits = 5 if row["origin_run"] == prior.ORIGIN else 6
        sources.append((source,index,digits))
        lineage.append(dict(run_id=row["run_id"],source_run=row["origin_run"],
            source_group=source.name,source_index=index,imported_step=row["resume_from"],
            source_latest_sha256=hashlib.sha256((source/"latest.pkl").read_bytes()).hexdigest(),
            source_numerical_sha256=cfg["source_sha256"],preserved_state_fields=sorted(state)))
    state = jax.tree.map(lambda *a:np.stack(a),*states)
    for age in (s for s in REFIT_STEPS if s <= rows[0]["resume_from"]):
        parts = [base.selected(prior.read_pickle(source/f"step_{age:0{digits}d}.pkl"),i)
                 for source,i,digits in sources]
        checkpoint = jax.tree.map(lambda *a:np.stack(a),*parts)
        if age == rows[0]["resume_from"]:
            for a,b in zip(jax.tree.leaves(checkpoint),jax.tree.leaves(state)):
                np.testing.assert_array_equal(a,b)
        old.snapshot(folder/f"step_{age:06d}.pkl",checkpoint)
    old.write_json(folder/"lineage.json",lineage)
    return state,[np.stack(traces,axis=1)],records


def run_group(name, seed, output, origins=None, stop=STEPS, commit=None,
              samples_per_cell=16, completed=False):
    group = group_name(name,seed,completed)
    rows = [r for r in manifest() if r["group"] == group]
    if not rows or not 0 < stop <= STEPS or stop % CHUNK:
        raise ValueError("Invalid campaign group or stop")
    began_run = time.perf_counter()
    folder = Path(output)/group
    folder.mkdir(parents=True,exist_ok=True)
    g,params,x,y = setup(name,seed,samples_per_cell)
    configuration = dict(cases=rows,samples=len(x),samples_per_cell=samples_per_cell,
        source_sha256=old.source_hash(),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        beta1=.9,beta2=.999,checkpoint_every=1000,refit_steps=list(REFIT_STEPS),
        target_spec=dict(raw_formula=FORMULAS[name],raw_continuous_rms=float(RAW_RMS[name]),
                         subtract_mean=False,frequencies=list(FREQUENCIES.get(name,()))))
    rc,rg,rt = map(jnp.asarray,zip(*(base.physical_rates(g,BASE_LR,r["prescription"],"sqrt_h") for r in rows)))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Existing run has a different configuration or source")
        saved = prior.read_pickle(folder/"latest.pkl")
        state,histories,records,timings = [saved[k] for k in ("state","histories","monitors","timings")]
    else:
        if rows[0]["resume_from"]:
            state,histories,records = import_cases(rows,folder,origins,params,samples_per_cell)
        else:
            initial = sweep.initial_state(params,x,y,g.centers)
            state = jax.tree.map(lambda a:jnp.stack([a]*len(rows)),initial)
            histories,records = [],base.monitors(g,state,rows)
            old.snapshot(folder/"step_000000.pkl",state)
            old.write_json(folder/"lineage.json",[dict(run_id=r["run_id"],source_run=None,imported_step=0) for r in rows])
        timings = []
        old.write_json(folder/"configuration.json",configuration)
        old.write_csv(folder/"cases.csv",rows)
        old.write_json(folder/"environment.json",dict(python=platform.python_version(),
            packages={p:importlib.metadata.version(p) for p in ("jax","jaxlib","optax","numpy","scipy")},
            devices=[str(d) for d in jax.devices()],device_kind=jax.devices()[0].device_kind))
        np.savez(folder/"initial.npz",**{k:np.asarray(v) for k,v in params.items()},alpha=g.alpha,
                 rate_c=np.asarray(rc),rate_gamma=np.asarray(rg),rate_center=np.asarray(rt))
    state = jax.tree.map(jnp.asarray,state)
    start = int(state["step"][0])
    if not np.all(np.asarray(state["step"]) == start) or sum(map(len,histories)) != start:
        raise ValueError("State ages and history disagree")
    if start > stop:
        raise ValueError("Requested stop precedes existing state")
    chunk = sweep.make_chunk("adam",g,x,y,CHUNK)
    checkpoint_seconds,compute_seconds = [],[]
    for age in range(start,stop,CHUNK):
        if np.all(np.asarray(state["failed_at"])):
            break
        began = time.perf_counter()
        state,trace = jax.block_until_ready(chunk(state,rc,rg,rt))
        seconds = time.perf_counter()-began
        compute_seconds.append(seconds)
        timings.append(dict(start=age,end=age+CHUNK,seconds=seconds,includes_compilation=age==start))
        histories.append(np.asarray(trace))
        records.extend(base.monitors(g,state,rows))
        if (age+CHUNK) % 1000 == 0:
            old.snapshot(folder/f"step_{age+CHUNK:06d}.pkl",state)
        if (age+CHUNK) % 1000 == 0 or age+CHUNK == stop or np.all(np.asarray(state["failed_at"])):
            began = time.perf_counter()
            status = base.persist(folder,state,histories,records,timings,rows,commit)
            checkpoint_seconds.append(time.perf_counter()-began)
            if (age+CHUNK) % 5000 == 0 or age+CHUNK == stop:
                print(json.dumps(status),flush=True)
    status = base.persist(folder,state,histories,records,timings,rows,commit)
    steady = [r["seconds"] for r in timings if not r["includes_compilation"]]
    return {**status,"new_training_seconds":sum(compute_seconds),"wall_seconds":time.perf_counter()-began_run,
        "median_seconds_per_200":float(np.median(steady)) if steady else None,
        "median_checkpoint_seconds":float(np.median(checkpoint_seconds)) if checkpoint_seconds else None}
