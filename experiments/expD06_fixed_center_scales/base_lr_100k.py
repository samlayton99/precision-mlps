"""Bounded base-rate comparison using the unchanged physical Adam kernel."""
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

from . import lr_sweep as sweep, lr_sweep_run as old, phase_space_100k as prior

RUN = "base-lr-100k-v1"
TARGETS = ("runge", "mixed", "five_sine")
BASE_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
SETTINGS = (("A", "h_inv_h", "sqrt_h"), ("B", "h_inv_h", "one"),
            ("C", "sqrt_h_inv_h", "sqrt_h"), ("D", "sqrt_h_inv_h", "one"))
STEPS, CHUNK = 100_000, 200
REFIT_STEPS = prior.REFIT_STEPS


def group_name(name, seed, base_lr, reused=False):
    return f"W512_{name}_adam_s{seed}_lr{base_lr:.0e}" + ("_reused" if reused else "")


def physical_rates(g, base_lr, prescription, center_factor):
    rc, rg = sweep.rates(g, "adam", prescription)
    factor = base_lr / sweep.BASE["adam"]
    return rc*factor, rg*factor, sweep.center_rate(g, "adam", center_factor)*factor


def manifest():
    templates = {(r["prescription"], r["center_factor"]): r
                 for r in sweep.manifest((0,), ("sqrt_h", "one"))
                 if (r["width"], r["target"], r["optimizer"]) == (512, "mixed", "adam")}
    g = prior.core.geometry(467)
    rows = []
    for name, seed, base_lr, (setting, arm, center) in itertools.product(
            TARGETS, (0, 1), BASE_RATES, SETTINGS):
        reused = base_lr == .001 and setting == "A"
        start = STEPS if reused else (20000 if base_lr == .001 and name != "five_sine" else 0)
        rc, rg, rt = physical_rates(g, base_lr, arm, center)
        group = group_name(name, seed, base_lr, reused)
        rows.append({**templates[arm, center], "run_id": f"{group}_{setting}",
            "group": group, "target": name, "seed": seed, "setting": setting,
            "base_lr": base_lr, "steps": STEPS, "eta_c": base_lr, "eta_gamma": base_lr,
            "rate_c_ordinary": float(rc[0]), "rate_c_min": float(rc[1:].min()),
            "rate_c_max": float(rc[1:].max()), "rate_bias": float(rc[0]),
            "rate_gamma": float(rg), "rate_center": float(rt), "resume_from": start,
            "origin_run": prior.RUN if reused else (prior.ORIGIN if start else "")})
    return rows


def selected(state, index):
    return jax.tree.map(lambda a: np.asarray(a)[index].copy(), state)


def import_cases(rows, folder, center_origin, phase_origin, params, samples_per_cell):
    """Import matching cases by identity, including every state leaf and trace."""
    states, traces, records, lineage, sources = [], [], [], [], []
    for row in rows:
        completed = row["resume_from"] == STEPS
        origin = Path(phase_origin if completed else center_origin)
        source = origin/old.group_name(512, row["target"], "adam", row["seed"], row["center_factor"])
        cfg = json.loads((source/"configuration.json").read_text())
        if cfg["source_sha256"] != old.source_hash() or cfg["samples_per_cell"] != samples_per_cell:
            raise ValueError("Historical numerical source or grid differs")
        keys = ("target", "seed", "width", "optimizer", "prescription", "center_factor",
                "initialization", "rate_c_ordinary", "rate_c_min", "rate_c_max", "rate_bias",
                "rate_gamma", "rate_center", "epsilon", "placement", "schedule", "dtype")
        indices = [i for i, candidate in enumerate(cfg["cases"])
                   if all(candidate[k] == row[k] for k in keys)]
        if len(indices) != 1:
            raise ValueError(f"No unique matching historical case for {row['run_id']}")
        index = indices[0]
        with np.load(source/"initial.npz") as initial:
            for key, value in params.items():
                np.testing.assert_array_equal(initial[key], np.asarray(value))
        saved = prior.read_pickle(source/"latest.pkl")
        state = selected(saved["state"], index)
        if int(state["step"]) != row["resume_from"] or int(state["failed_at"]):
            raise ValueError("Historical case is not finite at the required age")
        trace = np.concatenate(saved["histories"])[:, index, :]
        if trace.shape != (row["resume_from"], len(sweep.TRACE+sweep.CENTER_TRACE)):
            raise ValueError("Historical trace is incomplete")
        with np.load(source/"trace.npz") as archive:
            np.testing.assert_array_equal(trace, archive["values"][:, index, :])
        states.append(state)
        traces.append(trace)
        records.extend({**r, "run_id": row["run_id"]} for r in saved["monitors"]
                       if r["prescription"] == row["prescription"])
        sources.append((source, index, completed))
        lineage.append(dict(run_id=row["run_id"], source_run=row["origin_run"],
            source_group=source.name, source_index=index, imported_step=row["resume_from"],
            source_latest_sha256=hashlib.sha256((source/"latest.pkl").read_bytes()).hexdigest(),
            source_numerical_sha256=cfg["source_sha256"], preserved_state_fields=sorted(state)))
    state = jax.tree.map(lambda *a: np.stack(a), *states)
    checkpoints = REFIT_STEPS if rows[0]["resume_from"] == STEPS else old.SNAPSHOTS
    for step in checkpoints:
        parts = [selected(prior.read_pickle(source/f"step_{step:0{6 if completed else 5}d}.pkl"), i)
                 for source, i, completed in sources]
        checkpoint = jax.tree.map(lambda *a: np.stack(a), *parts)
        if step == rows[0]["resume_from"]:
            for a, b in zip(jax.tree.leaves(checkpoint), jax.tree.leaves(state)):
                np.testing.assert_array_equal(a, b)
        old.snapshot(folder/f"step_{step:06d}.pkl", checkpoint)
    old.write_json(folder/"lineage.json", lineage)
    return state, [np.stack(traces, axis=1)], records


def monitors(g, state, rows):
    records = []
    for i, row in enumerate(rows):
        if state["failed_at"][i]:
            continue
        p = {k: np.asarray(v[i]) for k, v in state["params"].items()}
        records.append(dict(run_id=row["run_id"], prescription=row["prescription"],
            step=int(state["step"][i]),
            abs_lambda_quantiles=np.quantile(abs(g.h*p["gamma"]), [0,.1,.5,.9,1]).tolist(),
            lambda_path=float(state["lambda_path"][i]),
            center_path_over_h=float(state["center_path_over_h"][i]),
            **old.center_diagnostics(g, p["centers"])))
    return records


def persist(folder, state, histories, records, timings, rows, commit):
    old.snapshot(folder/"latest.pkl", dict(state=state, histories=histories,
        monitors=records, timings=timings))
    with (folder/"trace.tmp").open("wb") as stream:
        np.savez_compressed(stream, values=np.concatenate(histories),
                           columns=np.array(sweep.TRACE+sweep.CENTER_TRACE))
    (folder/"trace.tmp").replace(folder/"trace.npz")
    old.write_json(folder/"monitors.json", records)
    old.write_json(folder/"timings.json", timings)
    status = dict(group=folder.name, step=int(state["step"][0]),
        run_ids=[r["run_id"] for r in rows], failed_at=np.asarray(state["failed_at"]).tolist(),
        current_mse=[float(v) if f == 0 else None for v,f in zip(state["mse"],state["failed_at"])])
    old.write_json(folder/"status.json", status)
    if commit:
        commit()
    return status


def run_group(name, seed, base_lr, output, center_origin=None, phase_origin=None,
              stop=STEPS, commit=None, samples_per_cell=16, reused=False):
    if name not in TARGETS or seed not in (0,1) or base_lr not in BASE_RATES:
        raise ValueError("Case is outside the fixed campaign")
    if not 0 < stop <= STEPS or stop % CHUNK or (reused and base_lr != .001):
        raise ValueError("Invalid stop or reuse group")
    began_run = time.perf_counter()
    group = group_name(name, seed, base_lr, reused)
    rows = [r for r in manifest() if r["group"] == group]
    folder = Path(output)/group
    folder.mkdir(parents=True, exist_ok=True)
    g, params, x, y = prior.setup(name, seed, samples_per_cell)
    configuration = dict(cases=rows, samples=len(x), samples_per_cell=samples_per_cell,
        source_sha256=old.source_hash(), runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        beta1=.9, beta2=.999, checkpoint_every=1000, refit_steps=list(REFIT_STEPS))
    rc, rg, rt = map(jnp.asarray, zip(*(physical_rates(g, base_lr, r["prescription"], r["center_factor"])
                                      for r in rows)))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Existing run has a different configuration or source")
        saved = prior.read_pickle(folder/"latest.pkl")
        state, histories, records, timings = [saved[k] for k in ("state","histories","monitors","timings")]
    else:
        if rows[0]["resume_from"]:
            state, histories, records = import_cases(rows, folder, center_origin, phase_origin, params, samples_per_cell)
        else:
            initial = sweep.initial_state(params, x, y, g.centers)
            state = jax.tree.map(lambda a: jnp.stack([a]*len(rows)), initial)
            histories, records = [], monitors(g, state, rows)
            old.snapshot(folder/"step_000000.pkl", state)
            old.write_json(folder/"lineage.json", [dict(run_id=r["run_id"], source_run=None, imported_step=0) for r in rows])
        timings = []
        old.write_json(folder/"configuration.json", configuration)
        old.write_csv(folder/"cases.csv", rows)
        old.write_json(folder/"environment.json", dict(python=platform.python_version(),
            packages={p: importlib.metadata.version(p) for p in ("jax","jaxlib","optax","numpy","scipy")},
            devices=[str(d) for d in jax.devices()], device_kind=jax.devices()[0].device_kind))
        np.savez(folder/"initial.npz", **{k: np.asarray(v) for k,v in params.items()},
                 alpha=g.alpha, rate_c=np.asarray(rc), rate_gamma=np.asarray(rg), rate_center=np.asarray(rt))
    state = jax.tree.map(jnp.asarray, state)
    start = int(state["step"][0])
    if not np.all(np.asarray(state["step"]) == start) or sum(map(len,histories)) != start:
        raise ValueError("State ages and history disagree")
    if start > stop and not reused:
        raise ValueError("Requested stop precedes existing state")
    chunk = sweep.make_chunk("adam", g, x, y, CHUNK)
    checkpoint_seconds, compute_seconds = [], []
    for age in range(start, stop, CHUNK):
        if np.all(np.asarray(state["failed_at"])):
            break
        began = time.perf_counter()
        state, trace = jax.block_until_ready(chunk(state, rc, rg, rt))
        seconds = time.perf_counter()-began
        compute_seconds.append(seconds)
        timings.append(dict(start=age, end=age+CHUNK, seconds=seconds, includes_compilation=age==start))
        histories.append(np.asarray(trace))
        records.extend(monitors(g, state, rows))
        if (age+CHUNK) % 1000 == 0:
            old.snapshot(folder/f"step_{age+CHUNK:06d}.pkl", state)
        if (age+CHUNK) % 1000 == 0 or age+CHUNK == stop or np.all(np.asarray(state["failed_at"])):
            began = time.perf_counter()
            status = persist(folder,state,histories,records,timings,rows,commit)
            checkpoint_seconds.append(time.perf_counter()-began)
            if (age+CHUNK) % 5000 == 0 or age+CHUNK == stop:
                print(json.dumps(status),flush=True)
    status = persist(folder,state,histories,records,timings,rows,commit)
    steady = [r["seconds"] for r in timings if not r["includes_compilation"]]
    return {**status, "new_training_seconds": sum(compute_seconds),
        "wall_seconds": time.perf_counter()-began_run,
        "median_seconds_per_200": float(np.median(steady)) if steady else None,
        "median_checkpoint_seconds": float(np.median(checkpoint_seconds)) if checkpoint_seconds else None}
