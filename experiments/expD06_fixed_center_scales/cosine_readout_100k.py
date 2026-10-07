"""Two fixed cosine readout interventions, preserving physical Adam state."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import function_sweep_100k as controls
from . import base_lr_100k as base, lr_sweep as sweep, lr_sweep_run as old
from .phase_space_100k import read_pickle

RUN = "cosine-readout-100k-v1"
STEPS, CHUNK, BASE_LR = controls.STEPS, controls.CHUNK, controls.BASE_LR
TARGETS, REFIT_STEPS = controls.TARGETS, controls.REFIT_STEPS
BOUNDS = {"early": (1, 50000), "late": (50001, 100000)}
ROOT = Path("results/checkpoint_D_optimizers/expD06_fixed_center_scales/cosine_readout_100k")


def group_name(name, seed, arm):
    return f"W512_{name}_adam_s{seed}_{arm}"


def manifest():
    rows = []
    for control in controls.manifest():
        rows.append({**control, "new_training": False, "taper_first": None, "taper_last": None,
                     "readout_rate_start": control["rate_bias"], "readout_rate_end": control["rate_bias"]})
        if control["setting"] != "C":
            continue
        for arm, (first, last) in BOUNDS.items():
            group = group_name(control["target"], control["seed"], arm)
            rows.append({**control, "run_id": group, "group": group, "setting": arm,
                "schedule": "cosine_readout", "new_training": True,
                "taper_first": first, "taper_last": last,
                "readout_rate_start": control["rate_bias"],
                "readout_rate_end": BASE_LR*2/467,
                "resume_from": 0 if arm == "early" else 50000,
                "origin_run": "" if arm == "early" else controls.RUN,
                "origin_group": "" if arm == "early" else control["group"]})
    return rows


def cosine_rate(update, first, last, high, low, xp=jnp):
    """One-based global updates, with exact applied endpoint rates."""
    update = xp.asarray(update, dtype=xp.float64)
    fraction = xp.clip((update-first)/(last-first), 0., 1.)
    rate = low+(high-low)*(1+xp.cos(np.pi*fraction))/2
    return xp.where(update <= first, high, xp.where(update >= last, low, rate))


def make_chunk(g, x, y, first, last, length=CHUNK, high=None, low=None):
    high = BASE_LR*np.sqrt(g.h) if high is None else high
    low = BASE_LR*g.h if low is None else low
    _, rate_gamma, rate_center = base.physical_rates(g, BASE_LR, "sqrt_h_inv_h", "sqrt_h")
    step = jax.vmap(sweep.make_step("adam", g, x, y))

    @jax.jit
    def chunk(state, high, low, rate_gamma, rate_center):
        def update(s, _):
            rate = cosine_rate(s["step"]+1, first, last, high, low)
            rc = jnp.broadcast_to(rate[:, None], (len(rate), len(g.alpha)))
            rg = jnp.full_like(rate, rate_gamma)
            rt = jnp.full_like(rate, rate_center)
            new, trace = step(s, rc, rg, rt)
            return new, (trace, rate)
        return jax.lax.scan(update, state, None, length=length)
    # Dynamic rate arguments retain the historical kernel's FP64 arithmetic;
    # baking them into XLA permits different constant-folded products.
    return lambda state: chunk(state, jnp.asarray(high), jnp.asarray(low),
                               jnp.asarray(rate_gamma), jnp.asarray(rate_center))


def import_late(row, folder, origin, params, samples_per_cell):
    """Branch the matching C case at 50k, never from its 100k latest state."""
    source = Path(origin)/row["origin_group"]
    cfg = json.loads((source/"configuration.json").read_text())
    control = next(r for r in controls.manifest() if (r["target"], r["seed"], r["setting"])
                   == (row["target"], row["seed"], "C"))
    if cfg["source_sha256"] != old.source_hash() or cfg["samples_per_cell"] != samples_per_cell:
        raise ValueError("Source numerical kernel or grid differs")
    matches = [i for i, candidate in enumerate(cfg["cases"]) if candidate == control]
    if len(matches) != 1:
        raise ValueError("No unique matching C case")
    index = matches[0]
    with np.load(source/"initial.npz") as initial:
        for key, value in params.items():
            np.testing.assert_array_equal(initial[key], np.asarray(value))
    checkpoint = source/"step_050000.pkl"
    selected = base.selected(read_pickle(checkpoint), index)
    if int(selected["step"]) != 50000 or int(selected["failed_at"]):
        raise ValueError("C source must be finite at exactly 50k")
    state = jax.tree.map(lambda a: a[None], selected)
    with np.load(source/"trace.npz") as saved:
        trace = saved["values"][:50000, index:index+1].copy()
        assert tuple(saved["columns"]) == sweep.TRACE+sweep.CENTER_TRACE
    assert trace.shape == (50000, 1, 15) and np.all(np.isfinite(trace))
    np.testing.assert_array_equal(trace[-1, 0, 0], selected["mse"])
    records = [{**r, "run_id": row["run_id"]} for r in json.loads((source/"monitors.json").read_text())
               if r["run_id"] == control["run_id"] and r["step"] <= 50000]
    for path in sorted(source.glob("step_*.pkl")):
        age = int(path.stem.split("_")[1])
        if age <= 50000:
            part = base.selected(read_pickle(path), index)
            old.snapshot(folder/path.name, jax.tree.map(lambda a: a[None], part))
    old.write_json(folder/"lineage.json", dict(source_run=controls.RUN,
        source_group=source.name, source_run_id=control["run_id"], source_index=index,
        imported_step=50000, source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_configuration_sha256=hashlib.sha256((source/"configuration.json").read_bytes()).hexdigest(),
        preserved_state_fields=sorted(selected)))
    return state, [trace], records


def run_group(name, seed, arm, output, origin=None, stop=STEPS, commit=None, samples_per_cell=16):
    group = group_name(name, seed, arm)
    rows = [r for r in manifest() if r["new_training"] and r["group"] == group]
    if len(rows) != 1 or not 0 < stop <= STEPS or stop % CHUNK:
        raise ValueError("Invalid campaign case or stop")
    row = rows[0]
    if stop <= row["resume_from"]:
        raise ValueError("Stop must follow the branch age")
    began_run = time.perf_counter()
    folder = Path(output)/group
    folder.mkdir(parents=True, exist_ok=True)
    g, params, x, y = controls.setup(name, seed, samples_per_cell)
    first, last = BOUNDS[arm]
    high, low = BASE_LR*np.sqrt(g.h), BASE_LR*g.h
    _, rate_gamma, rate_center = base.physical_rates(g, BASE_LR, "sqrt_h_inv_h", "sqrt_h")
    configuration = dict(cases=rows, samples=len(x), samples_per_cell=samples_per_cell,
        source_sha256=old.source_hash(), runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        target_source_sha256=hashlib.sha256(Path(controls.__file__).read_bytes()).hexdigest(),
        beta1=.9, beta2=.999, checkpoint_every=1000, refit_steps=list(REFIT_STEPS),
        schedule=dict(first=first, last=last, rate_high=high, rate_low=low,
            age="one-based global update: state.step + 1", placement="post_optimizer",
            rate_gamma=rate_gamma, rate_center=rate_center),
        target_spec=dict(raw_formula=controls.FORMULAS[name], raw_continuous_rms=float(controls.RAW_RMS[name]),
                         subtract_mean=False, frequencies=list(controls.FREQUENCIES.get(name, ()))))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Existing run has a different configuration or source")
        saved = read_pickle(folder/"latest.pkl")
        state, histories, records, timings = [saved[k] for k in ("state", "histories", "monitors", "timings")]
        with np.load(folder/"readout_rates.npz") as saved:
            rates = [saved["values"]]
    else:
        if arm == "late":
            state, histories, records = import_late(row, folder, origin, params, samples_per_cell)
            rates = [np.full((50000, 1), high)]
        else:
            initial = sweep.initial_state(params, x, y, g.centers)
            state = jax.tree.map(lambda a: a[None], initial)
            histories, rates, records = [], [], base.monitors(g, state, rows)
            old.snapshot(folder/"step_000000.pkl", state)
            old.write_json(folder/"lineage.json", dict(source_run=None, imported_step=0))
        timings = []
        old.write_json(folder/"configuration.json", configuration)
        old.write_csv(folder/"cases.csv", rows)
        old.write_json(folder/"environment.json", dict(python=platform.python_version(),
            packages={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "optax", "numpy", "scipy")},
            devices=[str(d) for d in jax.devices()], device_kind=jax.devices()[0].device_kind))
        np.savez(folder/"initial.npz", **{k: np.asarray(v) for k, v in params.items()}, alpha=g.alpha)
    state = jax.tree.map(jnp.asarray, state)
    start = int(state["step"][0])
    if sum(map(len, histories)) != start or sum(map(len, rates)) != start or start > stop:
        raise ValueError("State, traces, applied rates or stop disagree")
    chunk = make_chunk(g, x, y, first, last)
    short_chunk = make_chunk(g, x, y, first, last, length=100) if start < 200 else None
    checkpoint_seconds, compute_seconds = [], []

    def persist():
        status = base.persist(folder, state, histories, records, timings, rows, None)
        with (folder/"readout_rates.tmp").open("wb") as stream:
            np.savez_compressed(stream, values=np.concatenate(rates))
        (folder/"readout_rates.tmp").replace(folder/"readout_rates.npz")
        if commit:
            commit()
        return status

    age = start
    while age < stop and not np.all(np.asarray(state["failed_at"])):
        length = 100 if age < 200 else CHUNK
        began = time.perf_counter()
        state, (trace, applied_rate) = jax.block_until_ready((short_chunk if length == 100 else chunk)(state))
        seconds = time.perf_counter()-began
        compute_seconds.append(seconds)
        timings.append(dict(start=age, end=age+length, seconds=seconds,
                            includes_compilation=age in (start, 200), updates=length))
        age += length
        histories.append(np.asarray(trace))
        rates.append(np.asarray(applied_rate))
        records.extend(base.monitors(g, state, rows))
        if age % 1000 == 0 or age == 100:
            old.snapshot(folder/f"step_{age:06d}.pkl", state)
        if age % 1000 == 0 or age == stop or np.all(np.asarray(state["failed_at"])):
            began = time.perf_counter()
            status = persist()
            checkpoint_seconds.append(time.perf_counter()-began)
            if age % 5000 == 0 or age == stop:
                print(json.dumps(status), flush=True)
    status = persist()
    steady = [r["seconds"]*200/r["updates"] for r in timings if not r["includes_compilation"]]
    return {**status, "new_updates": age-start, "new_training_seconds": sum(compute_seconds),
        "wall_seconds": time.perf_counter()-began_run,
        "median_seconds_per_200": float(np.median(steady)) if steady else None,
        "median_checkpoint_seconds": float(np.median(checkpoint_seconds)) if checkpoint_seconds else None}
