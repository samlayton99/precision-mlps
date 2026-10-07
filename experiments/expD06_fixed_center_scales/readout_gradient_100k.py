"""Bounded from-scratch readout-gradient campaign and declared rate selection."""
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

from . import readout_gradient_kernel as kernel, function_sweep_100k as data
from . import base_lr_100k as base, lr_sweep_run as io
from .phase_space_100k import read_pickle

ROOT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales/readout_gradient_100k")
RUN = "readout-gradient-100k-v1"
STEPS, CHUNK = 100000, 200
REFIT_STEPS = data.REFIT_STEPS
DISCOVERY = ("mixed", "five_sine")
TRANSFER = ("runge", "five_sine_phase", "wavepacket")
RATE_CELLS = (("R0", .001, .5, 1.), ("Rlow", .0003, .5, 1.),
              ("Rhigh", .003, .5, 1.), ("Rh", .001, 1., 1.),
              ("Gsmall", .001, .5, .5), ("Bothsmall", .001, 1., .5))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rates(g, cell):
    _, eta, readout_power, slope_power = next(r for r in RATE_CELLS if r[0] == cell)
    return eta*g.h**readout_power, eta*g.h**(-slope_power), eta*np.sqrt(g.h)


def group_name(target, seed, rule, stage):
    return f"W512_{target}_s{seed}_{rule}_{stage}"


def manifest(stage="discovery", selection=None):
    if stage not in ("discovery", "transfer") or (stage == "transfer" and selection is None):
        raise ValueError("Transfer requires the fixed discovery selection")
    g = data.core.geometry(467)
    rows = []
    for name, seed, rule in itertools.product(DISCOVERY if stage == "discovery" else TRANSFER,
                                             (0, 1), kernel.RULES):
        cells = [r[0] for r in RATE_CELLS] if stage == "discovery" else [selection[rule]]
        for cell in cells:
            if cell is None:
                continue
            _, eta, ap, bp = next(r for r in RATE_CELLS if r[0] == cell)
            rc, rg, rt = rates(g, cell)
            group = group_name(name, seed, rule, stage)
            rows.append(dict(run_id=f"{group}_{cell}", group=group, target=name, seed=seed,
                rule=rule, rate_cell=cell, stage=stage, setting=rule, prescription=cell,
                base_lr=eta, readout_power=ap, slope_power=bp, center_factor="sqrt_h",
                width=512, n=g.n, h=g.h, optimizer="adam", dtype="float64",
                steps=STEPS, resume_from=0, rate_c=rc, rate_gamma=rg, rate_center=rt,
                epsilon=1e-8, tau=kernel.TAU, initialization="xavier_a_reference",
                slope_only=True, schedule="constant"))
    return rows


def select_rates(endpoints):
    """Select one cell per rule using all four discovery endpoints, never refits."""
    indexed = {(r["target"], r["seed"], r["setting"], r["prescription"]): r for r in endpoints}
    expected = set(itertools.product(DISCOVERY, (0, 1), kernel.RULES, [r[0] for r in RATE_CELLS]))
    if set(indexed) != expected or len(endpoints) != len(expected):
        raise ValueError("Selection requires the complete 144-case discovery matrix")
    candidates, chosen = [], {}
    for rule in kernel.RULES:
        eligible = []
        for cell, *_ in RATE_CELLS:
            cases = [indexed[name, seed, rule, cell] for name, seed in itertools.product(DISCOVERY, (0, 1))]
            values = [r["window_100k"] for r in cases]
            valid = all(not r["failed_at"] and r["recorded_updates"] == STEPS
                        and v is not None and np.isfinite(v) and v >= 0 for r, v in zip(cases, values))
            score = (float(np.mean(np.log(np.maximum(values, np.finfo(float).tiny)))) if valid else None)
            record = dict(rule=rule, rate_cell=cell, eligible=valid, log_score=score,
                          geometric_mean=float(np.exp(score)) if valid else None,
                          window_values=values)
            candidates.append(record)
            if valid:
                eligible.append(record)
        chosen[rule] = min(eligible, key=lambda r:r["log_score"])["rate_cell"] if eligible else None
    return dict(selected=chosen, candidates=candidates,
                criterion="Mean log of final 2000-update MSE over both discovery targets and both seeds")


def monitor(g, state, rows):
    records = base.monitors(g, state, rows)
    by_id = {r["run_id"]: i for i, r in enumerate(rows)}
    for record in records:
        i = by_id[record["run_id"]]
        c, gamma = [np.asarray(state["params"][key][i]) for key in ("c", "gamma")]
        gain = np.asarray(kernel.soft_gain(c[1:], g.alpha[1:]))
        record.update(readout_sign_counts=[int(np.sum(c[1:] < 0)), int(np.sum(c[1:] == 0))],
                      slope_negative_fraction=float(np.mean(gamma < 0)),
                      coefficient_groups={name:dict(mean_abs=float(np.mean(abs(c[1:][mask]))),
                          gain_quantiles=np.quantile(gain[mask], [0,.5,1]).tolist())
                          for name, mask in g.masks.items()})
    return records


def run_group(rows, output, stop=STEPS, commit=None, samples_per_cell=16):
    if not rows or len({r["group"] for r in rows}) != 1 or not 0 < stop <= STEPS or stop % CHUNK:
        raise ValueError("Invalid group or stop")
    first = rows[0]
    began_run = time.perf_counter()
    folder = Path(output)/first["group"]
    folder.mkdir(parents=True, exist_ok=True)
    g, params, x, y = data.setup(first["target"], first["seed"], samples_per_cell)
    config = dict(cases=rows, samples=len(x), samples_per_cell=samples_per_cell,
        historical_source_sha256=io.source_hash(), kernel_sha256=sha(kernel.__file__),
        runner_sha256=sha(__file__), target_source_sha256=sha(data.__file__),
        beta1=.9, beta2=.999, epsilon=1e-8, full_state_every=1000, publish_every=5000,
        refit_steps=list(REFIT_STEPS), origin="paired initialization; zero moments; no trained-state import")
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != config:
            raise ValueError("Existing state has different source or configuration")
        saved = read_pickle(folder/"latest.pkl")
        state, histories, monitors, timings = [saved[k] for k in ("state", "histories", "monitors", "timings")]
    else:
        initial = kernel.initial_state(params, x, y, g)
        state = jax.tree.map(lambda a:jnp.stack([a]*len(rows)), initial)
        histories, monitors, timings = [], monitor(g, state, rows), []
        io.write_json(folder/"configuration.json", config)
        io.write_csv(folder/"cases.csv", rows)
        io.write_json(folder/"environment.json", dict(python=platform.python_version(),
            packages={p:importlib.metadata.version(p) for p in ("jax","jaxlib","optax","numpy","scipy")},
            device_kind=jax.devices()[0].device_kind, x64_enabled=jax.config.x64_enabled))
        np.savez(folder/"initial.npz", **{k:np.asarray(v) for k,v in params.items()},
                 alpha=g.alpha, initial_gain=np.asarray(initial["initial_gain"]))
        io.snapshot(folder/"step_000000.pkl", state)
    state = jax.tree.map(jnp.asarray, state)
    start = int(state["step"][0])
    if start > stop or not np.all(np.asarray(state["step"]) == start) or sum(map(len, histories)) != start:
        raise ValueError("State, history and requested stop disagree")
    rate_vectors = tuple(jnp.array([r[k] for r in rows]) for k in ("rate_c", "rate_gamma", "rate_center"))
    chunk = kernel.make_chunk(g, x, y, first["rule"], CHUNK)
    short = kernel.make_chunk(g, x, y, first["rule"], 100) if start < 200 else None
    computation, checkpointing = [], []

    def persist():
        io.snapshot(folder/"latest.pkl", dict(state=state, histories=histories, monitors=monitors, timings=timings))
        with (folder/"trace.tmp").open("wb") as stream:
            np.savez_compressed(stream, values=np.concatenate(histories), columns=np.array(kernel.TRACE))
        (folder/"trace.tmp").replace(folder/"trace.npz")
        io.write_json(folder/"monitors.json", monitors)
        io.write_json(folder/"timings.json", timings)
        status = dict(group=first["group"], step=int(state["step"][0]), run_ids=[r["run_id"] for r in rows],
                      failed_at=np.asarray(state["failed_at"]).tolist(),
                      current_mse=[float(v) if f == 0 else None for v,f in zip(state["mse"], state["failed_at"])])
        io.write_json(folder/"status.json", status)
        if commit:
            commit()
        print(json.dumps(status), flush=True)
        return status

    age = start
    while age < stop and not np.all(np.asarray(state["failed_at"])):
        length = 100 if age < 200 else CHUNK
        began = time.perf_counter()
        state, trace = jax.block_until_ready((short if length == 100 else chunk)(state, *rate_vectors))
        elapsed = time.perf_counter()-began
        computation.append(elapsed)
        timings.append(dict(start=age, end=age+length, seconds=elapsed, updates=length,
                            includes_compilation=age in (start, 200)))
        age += length
        histories.append(np.asarray(trace))
        monitors.extend(monitor(g, state, rows))
        if age % 1000 == 0 or age == 100 or age == stop:
            io.snapshot(folder/f"step_{age:06d}.pkl", state)
        if age % 5000 == 0 or age == stop or np.all(np.asarray(state["failed_at"])):
            began = time.perf_counter()
            status = persist()
            checkpointing.append(time.perf_counter()-began)
    if age == start:
        status = persist()
    from .base_lr_100k_analysis import scores
    endpoints = [scores(row, np.concatenate(histories)[:, i], int(state["failed_at"][i]))[0]
                 for i,row in enumerate(rows)] if age == STEPS or np.all(np.asarray(state["failed_at"])) else []
    io.write_json(folder/"endpoint_scores.json", endpoints)
    if commit:
        commit()
    return {**status, "endpoints":endpoints, "new_case_updates":(age-start)*len(rows),
            "new_training_seconds":sum(computation), "checkpoint_seconds":sum(checkpointing),
            "wall_seconds":time.perf_counter()-began_run}
