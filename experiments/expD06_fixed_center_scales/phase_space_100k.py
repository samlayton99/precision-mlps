"""The two-arm, 16-trajectory Adam continuation experiment (artifacts only)."""
from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import pickle
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import core, lr_sweep as sweep
from . import lr_sweep_run as old

RUN = "phase-space-100k-v1"
ORIGIN = "center-wiggle-20k-v1"
TARGETS = ("runge", "mixed", "three_sine", "five_sine")
FREQUENCIES = {"mixed": (1, 10), "three_sine": (1, 4, 16),
               "five_sine": (1, 2, 4, 8, 16)}
ARMS = ("h_inv_h", "h_inv_h2")
INDICES = np.array([2, 4])
STEPS = 100_000
CHUNK = 200
REFIT_STEPS = (0, 1000, 5000, 10000, 20000, *range(25000, STEPS+1, 5000))


def target(x, name, xp=jnp):
    if name in ("runge", "mixed"):
        return sweep.target(x, name, xp)
    frequencies = FREQUENCIES[name]
    return np.sqrt(2/len(frequencies))*sum(xp.sin(2*np.pi*k*x) for k in frequencies)


def setup(name, seed, samples_per_cell=16):
    g = core.geometry(sweep.WIDTHS[512])
    c, gamma = core.initial_physical(g, seed, "xavier_a_reference")
    params = dict(c=jnp.asarray(c), gamma=jnp.asarray(gamma), centers=jnp.asarray(g.centers))
    x = jnp.linspace(-1., 1., samples_per_cell*g.n+1)
    return g, params, x, target(x, name)


def group_name(name, seed):
    return old.group_name(512, name, "adam", seed, "sqrt_h")


def manifest():
    templates = {r["prescription"]: r for r in sweep.manifest((0,), ("sqrt_h",))
                 if (r["width"], r["target"], r["optimizer"]) == (512, "mixed", "adam")}
    rows = []
    for name, seed, arm in itertools.product(TARGETS, (0, 1), ARMS):
        rows.append({**templates[arm], "target": name, "seed": seed, "steps": STEPS,
            "run_id": f"W512_{name}_adam_{arm}_s{seed}_centers_sqrt_h",
            "resume_from": 20000 if name in ("runge", "mixed") else 0})
    return rows


def select_state(state):
    """Slice every leaf, including cached gradients, moments, ages and paths."""
    if any(np.asarray(a).shape[0] != 9 for a in jax.tree.leaves(state)):
        raise ValueError("Expected the historical nine-arm state")
    return jax.tree.map(lambda a: np.asarray(a)[INDICES].copy(), state)


def read_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def import_origin(folder, destination, name, seed, samples_per_cell):
    cfg = json.loads((folder/"configuration.json").read_text())
    if cfg["source_sha256"] != old.source_hash() or cfg["samples_per_cell"] != samples_per_cell:
        raise ValueError("Historical numerical source or training grid differs")
    for i, arm in zip(INDICES, ARMS):
        row = cfg["cases"][int(i)]
        expected = (name, seed, arm, 512, "adam", "sqrt_h")
        if tuple(row[k] for k in ("target", "seed", "prescription", "width", "optimizer", "center_factor")) != expected:
            raise ValueError("Historical cases do not match this continuation")
    saved = read_pickle(folder/"latest.pkl")
    state = select_state(saved["state"])
    if not np.all(state["step"] == 20000) or np.any(state["failed_at"]):
        raise ValueError("Expected finite completed 20k inputs")
    histories = [np.asarray(a)[:, INDICES, :].copy() for a in saved["histories"]]
    if sum(len(a) for a in histories) != 20000:
        raise ValueError("Historical per-update trace is incomplete")
    for step in old.SNAPSHOTS:
        original = select_state(read_pickle(folder/f"step_{step:05d}.pkl"))
        if step == 20000:
            for a, b in zip(jax.tree.leaves(original), jax.tree.leaves(state)):
                np.testing.assert_array_equal(a, b)
        old.snapshot(destination/f"step_{step:06d}.pkl", original)
    lineage = dict(source_run=ORIGIN, source_group=folder.name, imported_step=20000,
        source_latest_sha256=hashlib.sha256((folder/"latest.pkl").read_bytes()).hexdigest(),
        source_numerical_sha256=cfg["source_sha256"], selected_indices=INDICES.tolist(),
        preserved_state_fields=sorted(state), preserved_history_updates=20000)
    old.write_json(destination/"lineage.json", lineage)
    return state, histories, [r for r in saved["monitors"] if r["prescription"] in ARMS]


def monitors(g, state):
    rows = []
    for i, arm in enumerate(ARMS):
        if state["failed_at"][i]:
            continue
        p = {k: np.asarray(v[i]) for k, v in state["params"].items()}
        rows.append(dict(step=int(state["step"][i]), prescription=arm,
            abs_lambda_quantiles=np.quantile(abs(g.h*p["gamma"]), [0,.1,.5,.9,1]).tolist(),
            lambda_path=float(state["lambda_path"][i]),
            center_path_over_h=float(state["center_path_over_h"][i]),
            **old.center_diagnostics(g, p["centers"])))
    return rows


def run_group(name, seed, output, origin, stop=STEPS, commit=None, samples_per_cell=16):
    if name not in TARGETS or seed not in (0, 1) or not 0 < stop <= STEPS or stop % CHUNK:
        raise ValueError("Invalid campaign case or stop")
    folder = Path(output)/group_name(name, seed)
    folder.mkdir(parents=True, exist_ok=True)
    g, params, x, y = setup(name, seed, samples_per_cell)
    rows = [r for r in manifest() if (r["target"], r["seed"]) == (name, seed)]
    configuration = dict(cases=rows, samples_per_cell=samples_per_cell,
        samples=len(x), source_sha256=old.source_hash(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frequencies=FREQUENCIES.get(name), beta1=.9, beta2=.999,
        checkpoint_every=1000, refit_steps=REFIT_STEPS)
    # JSON round trip also normalizes tuples before comparing a resumed configuration.
    configuration = json.loads(json.dumps(configuration))
    rc, rg = map(jnp.asarray, zip(*(sweep.rates(g, "adam", a) for a in ARMS)))
    rt = jnp.full(2, sweep.center_rate(g, "adam", "sqrt_h"))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Existing continuation has a different configuration or source")
        saved = read_pickle(folder/"latest.pkl")
        state, histories, records, timings = [saved[k] for k in ("state", "histories", "monitors", "timings")]
    else:
        if name in ("runge", "mixed"):
            state, histories, records = import_origin(Path(origin)/group_name(name, seed), folder,
                                                      name, seed, samples_per_cell)
        else:
            initial = sweep.initial_state(params, x, y, g.centers)
            state = jax.tree.map(lambda a: jnp.stack([a, a]), initial)
            histories, records = [], monitors(g, state)
            old.snapshot(folder/"step_000000.pkl", state)
            old.write_json(folder/"lineage.json", dict(source_run=None, imported_step=0))
        timings = []
        old.write_json(folder/"configuration.json", configuration)
        old.write_csv(folder/"cases.csv", rows)
        old.write_json(folder/"environment.json", dict(python=platform.python_version(),
            packages={p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "optax", "numpy", "scipy")},
            devices=[str(d) for d in jax.devices()], device_kind=jax.devices()[0].device_kind))
        np.savez(folder/"initial.npz", **{k: np.asarray(v) for k,v in params.items()},
                 alpha=g.alpha, rate_c=np.asarray(rc), rate_gamma=np.asarray(rg), rate_center=np.asarray(rt))
    state = jax.tree.map(jnp.asarray, state)
    start = int(state["step"][0])
    if not np.all(np.asarray(state["step"]) == start) or sum(map(len, histories)) != start:
        raise ValueError("State age and trace length disagree")
    chunk = sweep.make_chunk("adam", g, x, y, CHUNK)
    for age in range(start, stop, CHUNK):
        began = time.perf_counter()
        state, trace = jax.block_until_ready(chunk(state, rc, rg, rt))
        timings.append(dict(start=age, end=age+CHUNK, seconds=time.perf_counter()-began,
                            includes_compilation=age == start))
        histories.append(np.asarray(trace))
        records.extend(monitors(g, state))
        if (age+CHUNK) % 1000 == 0:
            old.snapshot(folder/f"step_{age+CHUNK:06d}.pkl", state)
        if (age+CHUNK) % 1000 == 0 or age+CHUNK == stop:
            old.snapshot(folder/"latest.pkl", dict(state=state, histories=histories,
                                                   monitors=records, timings=timings))
            with (folder/"trace.tmp").open("wb") as stream:
                np.savez_compressed(stream, values=np.concatenate(histories),
                                    columns=np.array(sweep.trace_columns(params)))
            (folder/"trace.tmp").replace(folder/"trace.npz")
            old.write_json(folder/"monitors.json", records)
            old.write_json(folder/"timings.json", timings)
            status = dict(group=folder.name, step=age+CHUNK,
                failed_at=np.asarray(state["failed_at"]).tolist(),
                current_mse=[float(v) if f == 0 else None for v,f in zip(state["mse"], state["failed_at"])])
            old.write_json(folder/"status.json", status)
            if commit:
                commit()
            if (age+CHUNK) % 5000 == 0 or age+CHUNK == stop:
                print(json.dumps(status), flush=True)
    status = json.loads((folder/"status.json").read_text())
    steady = [t["seconds"] for t in timings if not t["includes_compilation"]]
    return {**status, "median_seconds_per_200": float(np.median(steady)) if steady else None,
            "new_training_seconds": sum(t["seconds"] for t in timings)}
