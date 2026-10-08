"""Continue the sixteen declared sine trajectories without changing their rules."""
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import readout_gradient_100k as prior

ROOT = prior.ROOT.parent/"readout_gradient_300k"
RUN = "readout-gradient-300k-v1"
START, STEPS, CHUNK = 100000, 300000, 200
TARGETS = ("five_sine", "five_sine_phase")
RULES = ("ordinary", "hard_pre", "soft_pre", "frozen_pre")
REFIT_STEPS = tuple(range(START, STEPS+1, 10000))


def manifest():
    rows = prior.manifest()+prior.manifest("transfer", {r:"R0" for r in prior.kernel.RULES})
    return [{**r, "steps":STEPS, "resume_from":START} for r in rows
            if r["target"] in TARGETS and r["rule"] in RULES and r["rate_cell"] == "R0"]


def same_tree(first, second):
    assert jax.tree.structure(first) == jax.tree.structure(second)
    for a,b in zip(jax.tree.leaves(first), jax.tree.leaves(second)):
        np.testing.assert_array_equal(a,b)


def origin_state(row, origin, samples_per_cell=16):
    """Select this run's entire state, including moments, age, gains and history."""
    folder = Path(origin)/row["group"]
    cfg = json.loads((folder/"configuration.json").read_text())
    expected = {**row, "steps":prior.STEPS, "resume_from":0}
    index = cfg["cases"].index(expected)
    assert cfg["samples_per_cell"] == samples_per_cell
    assert cfg["samples"] == samples_per_cell*467+1
    assert cfg["kernel_sha256"] == prior.sha(prior.kernel.__file__)
    assert cfg["runner_sha256"] == prior.sha(prior.__file__)
    assert cfg["target_source_sha256"] == prior.sha(prior.data.__file__)
    assert cfg["historical_source_sha256"] == prior.io.source_hash()
    saved = prior.read_pickle(folder/"latest.pkl")
    state = jax.tree.map(lambda a:np.array(a[index:index+1],copy=True), saved["state"])
    assert int(state["step"][0]) == START and int(state["failed_at"][0]) == 0
    checkpoint = prior.read_pickle(folder/f"step_{START:06d}.pkl")
    same_tree(state, jax.tree.map(lambda a:a[index:index+1], checkpoint))
    histories = [np.array(a[:,index:index+1],copy=True) for a in saved["histories"]]
    assert sum(map(len,histories)) == START
    with np.load(folder/"trace.npz") as trace:
        assert tuple(trace["columns"]) == prior.kernel.TRACE
        np.testing.assert_array_equal(np.concatenate(histories), trace["values"][:,index:index+1])
    lineage = dict(source_run=prior.RUN, source_group=row["group"], source_index=index,
        source_run_id=row["run_id"], start=START,
        source_configuration_sha256=prior.sha(folder/"configuration.json"),
        source_checkpoint_sha256=prior.sha(folder/f"step_{START:06d}.pkl"),
        source_latest_sha256=prior.sha(folder/"latest.pkl"),
        source_trace_sha256=prior.sha(folder/"trace.npz"))
    monitors = [r for r in saved["monitors"] if r["run_id"] == row["run_id"]]
    return state, histories, monitors, lineage


def run_case(row, output, origin, stop=STEPS, commit=None, samples_per_cell=16):
    if row not in manifest() or not START <= stop <= STEPS or stop % CHUNK:
        raise ValueError("Only declared continuations between 100k and 300k are allowed")
    folder = Path(output)/row["group"]
    folder.mkdir(parents=True,exist_ok=True)
    g, _, x, y = prior.data.setup(row["target"],row["seed"],samples_per_cell)
    config = dict(cases=[row], samples=len(x), samples_per_cell=samples_per_cell,
        historical_source_sha256=prior.io.source_hash(), kernel_sha256=prior.sha(prior.kernel.__file__),
        runner_sha256=prior.sha(__file__), prior_runner_sha256=prior.sha(prior.__file__),
        target_source_sha256=prior.sha(prior.data.__file__), beta1=.9, beta2=.999, epsilon=1e-8,
        full_state_every=1000, publish_every=5000, refit_steps=list(REFIT_STEPS),
        origin="own 100k state; unchanged gradients, moments, gains, rates and data")
    began = time.perf_counter()
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != config:
            raise ValueError("Existing continuation has different source or configuration")
        saved = prior.read_pickle(folder/"latest.pkl")
        state, histories, monitors, timings = [saved[k] for k in ("state","histories","monitors","timings")]
    else:
        state, histories, monitors, lineage = origin_state(row,origin,samples_per_cell)
        timings = []
        prior.io.write_json(folder/"configuration.json",config)
        prior.io.write_json(folder/"lineage.json",lineage)
        prior.io.write_json(folder/"environment.json",dict(python=platform.python_version(),
            packages={p:importlib.metadata.version(p) for p in ("jax","jaxlib","optax","numpy","scipy")},
            device_kind=jax.devices()[0].device_kind,x64_enabled=jax.config.x64_enabled))
        prior.io.snapshot(folder/f"step_{START:06d}.pkl",state)
    state = jax.tree.map(jnp.asarray,state)
    start = age = int(state["step"][0])
    if start > stop or sum(map(len,histories)) != start:
        raise ValueError("Continuation state, trace and requested stop disagree")
    rates = tuple(jnp.array([row[k]]) for k in ("rate_c","rate_gamma","rate_center"))
    chunk = prior.kernel.make_chunk(g,x,y,row["rule"],CHUNK)

    def persist():
        prior.io.snapshot(folder/"latest.pkl",dict(state=state,histories=histories,monitors=monitors,timings=timings))
        with (folder/"trace.tmp").open("wb") as stream:
            np.savez_compressed(stream,values=np.concatenate(histories),columns=np.array(prior.kernel.TRACE))
        (folder/"trace.tmp").replace(folder/"trace.npz")
        prior.io.write_json(folder/"monitors.json",monitors)
        prior.io.write_json(folder/"timings.json",timings)
        failed = int(state["failed_at"][0])
        status = dict(group=row["group"],run_id=row["run_id"],step=age,failed_at=failed,
            current_mse=float(state["mse"][0]) if not failed else None,
            window_mse=float(np.concatenate(histories)[-2000:,0,0].mean()) if not failed else None)
        prior.io.write_json(folder/"status.json",status)
        if commit:commit()
        print(json.dumps(status),flush=True)
        return status

    while age < stop and not int(state["failed_at"][0]):
        tick = time.perf_counter()
        state, trace = jax.block_until_ready(chunk(state,*rates))
        timings.append(dict(start=age,end=age+CHUNK,seconds=time.perf_counter()-tick,
                            includes_compilation=age==start))
        histories.append(np.asarray(trace))
        age += CHUNK
        monitors.extend(prior.monitor(g,state,[row]))
        if age % 1000 == 0 or age == stop or int(state["failed_at"][0]):
            prior.io.snapshot(folder/f"step_{age:06d}.pkl",state)
        if age % 5000 == 0 or age == stop or int(state["failed_at"][0]):
            status = persist()
    if age == start:status = persist()
    return {**status,"new_case_updates":age-start,"wall_seconds":time.perf_counter()-began}
