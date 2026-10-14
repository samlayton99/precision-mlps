"""Five-case training groups with exact own-state continuation and no test access."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.expD06_fixed_center_scales import lr_sweep_run as io
from . import data, kernel, study


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def source_hashes():
    return {name:sha(module.__file__) for name, module in (("data",data), ("kernel",kernel), ("study",study))} | {"runner":sha(__file__)}


def endpoints(rows, trace, validation, failed):
    result = []
    age = len(trace)
    for index, row in enumerate(rows):
        values = [record["mse"][index] for record in validation if record["step"] in data.LATE_AGES]
        complete_values = [v for v in values if v is not None and np.isfinite(v)]
        window = trace[-2000:, index, 0]
        result.append({**row, "recorded_updates":age, "failed_at":int(failed[index]),
                       "train_window_mse":float(np.mean(window)) if age >= 2000 and np.isfinite(window).all() else None,
                       "validation_late_count":len(complete_values),
                       "validation_late_mean":float(np.mean(complete_values)) if len(complete_values) == len(data.LATE_AGES) else None})
    return result


def run_group(rows, root, stop=data.STEPS, commit=None, counts=None):
    if not rows or len(rows) > 5 or len({r["group"] for r in rows}) != 1 or not 0 < stop <= data.STEPS:
        raise ValueError("Invalid group or update budget")
    first = rows[0]
    folder = Path(root) / first["group"]
    folder.mkdir(parents=True, exist_ok=True)
    p, x, y, xv, yv = data.setup(first["seed"], first["r"], first["kappa"], first["direction"], first["width"], counts)
    configuration = dict(cases=rows, source_sha256=source_hashes(), train_samples=len(x), validation_samples=len(xv),
                         beta1=.9, beta2=.999, epsilon=1e-8, late_ages=list(data.LATE_AGES),
                         refit_ages=list(data.REFIT_AGES), test_access=False)
    learned = first["direction"] == "learned"
    if not jax.config.x64_enabled:
        raise RuntimeError("FP64 is required")
    x, y, xv, yv = map(jnp.asarray, (x, y, xv, yv))
    validation_function = jax.jit(jax.vmap(lambda params:2*kernel.loss(params, xv, yv)))
    if (folder / "latest.pkl").exists():
        if json.loads((folder / "configuration.json").read_text()) != configuration:
            raise ValueError("Checkpoint numerical source or configuration changed")
        saved = read(folder / "latest.pkl")
        state = jax.tree.map(jnp.asarray, saved["state"])
        histories, validation, timings = (saved[k] for k in ("histories", "validation", "timings"))
    else:
        initial = kernel.initial_state(p, x, y, learned)
        state = jax.tree.map(lambda a:jnp.stack([a]*len(rows)), initial)
        histories, validation, timings = [], [], []
        io.write_json(folder / "configuration.json", configuration)
        io.write_json(folder / "environment.json", dict(packages={name:importlib.metadata.version(name)
            for name in ("jax", "jaxlib", "numpy", "scipy")}, device_kind=jax.devices()[0].device_kind,
            x64_enabled=jax.config.x64_enabled))
        np.savez_compressed(folder / "data.npz", train_x=np.asarray(x), train_y=np.asarray(y),
                            validation_x=np.asarray(xv), validation_y=np.asarray(yv))
        np.savez(folder / "initial.npz", **p)
        io.snapshot(folder / "step_000000.pkl", state)
    age = int(state["step"][0])
    if age > stop or not np.all(np.asarray(state["step"]) == age) or sum(map(len, histories)) != age:
        raise ValueError("State, history and requested age disagree")
    rate_c = jnp.array([r["rate_c"] for r in rows])
    rate_gamma = jnp.array([r["rate_gamma"] for r in rows])
    snapshot_ages = set((1, 10, 100, *range(1000, data.STEPS+1, 1000), *data.LATE_AGES))
    chunks = {}
    start_age = age
    publication_seconds = []

    def validate():
        values = np.asarray(jax.block_until_ready(validation_function(state["params"])))
        failed = np.asarray(state["failed_at"])
        validation.append(dict(step=age, mse=[float(v) if not f and np.isfinite(v) else None for v,f in zip(values, failed)]))

    def publish():
        begin = time.perf_counter()
        io.snapshot(folder / "latest.pkl", dict(state=state, histories=histories, validation=validation, timings=timings))
        trace = np.concatenate(histories) if histories else np.empty((0,len(rows),len(kernel.TRACE)))
        temporary = folder / "trace.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, values=trace, columns=np.array(kernel.TRACE))
        temporary.replace(folder / "trace.npz")
        io.write_json(folder / "validation.json", validation)
        io.write_json(folder / "timings.json", timings)
        failed = np.asarray(state["failed_at"])
        status = dict(group=first["group"], step=age, failed_at=failed.tolist(),
                      train_mse=[float(v) if not f else None for v,f in zip(np.asarray(state["mse"]),failed)],
                      latest_validation=validation[-1] if validation else None,
                      max_unit_norm_error=float(np.max(abs(np.linalg.norm(np.asarray(state["params"]["u"]),axis=2)-1))))
        io.write_json(folder / "status.json", status)
        if age == data.STEPS or np.all(failed):
            io.write_json(folder / "endpoints.json", endpoints(rows, trace, validation, failed))
        if commit:
            commit()
        publication_seconds.append(time.perf_counter()-begin)
        print(json.dumps(status), flush=True)
        return status

    if age == 0 and not validation:
        validate()
    while age < stop and not np.all(np.asarray(state["failed_at"])):
        next_age = min(stop, (age//200+1)*200, *[t for t in (1,10,100) if t > age])
        length = next_age-age
        includes_compilation = length not in chunks
        if includes_compilation:
            chunks[length] = kernel.make_chunk(x, y, learned, length)
        begin = time.perf_counter()
        state, trace = jax.block_until_ready(chunks[length](state, rate_c, rate_gamma))
        timings.append(dict(start=age, end=next_age, seconds=time.perf_counter()-begin,
                            updates=length, includes_compilation=includes_compilation))
        histories.append(np.asarray(trace))
        age = next_age
        if age % 1000 == 0 or age in data.LATE_AGES:
            validate()
        if age in snapshot_ages or age == stop:
            io.snapshot(folder / f"step_{age:06d}.pkl", state)
        if age % 5000 == 0 or age == stop or np.all(np.asarray(state["failed_at"])):
            status = publish()
    if age == start_age:
        status = publish()
    steady = [r["seconds"] / r["updates"] for r in timings if not r["includes_compilation"]]
    summary = dict(**status, new_case_updates=(age-start_age)*len(rows),
                   seconds_per_group_update=float(np.median(steady)) if steady else None,
                   publication_seconds=sum(publication_seconds),
                   endpoints=json.loads((folder / "endpoints.json").read_text()) if (folder / "endpoints.json").exists() else [])
    io.write_json(folder / "summary.json", summary)
    if commit:
        commit()
    return summary
