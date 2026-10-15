"""Resumable paired batches with immutable construction references and no test access."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.expD06_fixed_center_scales import lr_sweep_run as io, phase_space_100k
from experiments.expH07_scale_acquisition import kernel as previous_kernel
from . import data, kernel, study


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def source_hashes():
    modules = dict(data=data,kernel=kernel,study=study,previous_kernel=previous_kernel,
        previous_data=data.previous,construction=data.core,targets=data.functions,
        original_targets=phase_space_100k,checkpoint_io=io)
    return {k:sha(v.__file__) for k,v in modules.items()} | {"runner":sha(__file__)}


def endpoints(rows,trace,validation,failed):
    result = []
    for i,row in enumerate(rows):
        values = [v["mse"][i] for v in validation if v["step"] in data.LATE_AGES]
        good = [v for v in values if v is not None and np.isfinite(v)]
        window = trace[-2000:,i,0]
        result.append(dict(**row,recorded_updates=len(trace),failed_at=int(failed[i]),
            train_window_mse=float(window.mean()) if len(window)==2000 and np.isfinite(window).all() else None,
            validation_late_count=len(good),validation_late_mean=float(np.mean(good))
            if len(good)==len(data.LATE_AGES) else None))
    return result


def run_group(rows,root,stop=data.STEPS,commit=None,counts=None):
    if not rows or len(rows)>4 or len({r["group"] for r in rows})!=1 or not 0<stop<=data.STEPS:
        raise ValueError("Invalid group or update budget")
    first = rows[0]
    folder = Path(root)/first["group"]
    folder.mkdir(parents=True,exist_ok=True)
    p,geo,x,y,xv,yv = data.setup(first,counts)
    rate_values = jax.tree.map(lambda *a:np.stack(a),*[data.rates(r,geo) for r in rows])
    configuration = dict(cases=rows,source_sha256=source_hashes(),train_samples=len(x),
        validation_samples=len(xv),beta1=.9,beta2=.999,epsilon=kernel.EPSILON,
        input_scale=first["input_scale"],h_grid=float(geo["h_grid"]),
        core_intervals=int(geo["core_intervals"]),halo_radius=int(geo["halo_radius"]),
        rates_sha256={k:array_sha(v) for k,v in rate_values.items()},
        late_ages=list(data.LATE_AGES),refit_ages=list(data.REFIT_AGES),test_access=False)
    learned = first["direction"] == "learned"
    if not jax.config.x64_enabled:
        raise RuntimeError("FP64 is required")
    x,y,xv,yv = map(jnp.asarray,(x,y,xv,yv))
    rates = jax.tree.map(jnp.asarray,rate_values)
    validation_function = jax.jit(jax.vmap(lambda params:2*kernel.loss(params,xv,yv)))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Checkpoint source or configuration changed")
        saved = read(folder/"latest.pkl")
        state = jax.tree.map(jnp.asarray,saved["state"])
        histories,validation,timings = (saved[k] for k in ("histories","validation","timings"))
    else:
        initial = kernel.initial_state(p,x,y,learned)
        state = jax.tree.map(lambda a:jnp.stack([a]*len(rows)),initial)
        histories,validation,timings = [],[],[]
        io.write_json(folder/"configuration.json",configuration)
        io.write_json(folder/"environment.json",dict(packages={name:importlib.metadata.version(name)
            for name in ("jax","jaxlib","numpy","scipy")},device_kind=jax.devices()[0].device_kind,
            x64_enabled=jax.config.x64_enabled))
        np.savez_compressed(folder/"data.npz",train_x=np.asarray(x),train_y=np.asarray(y),
            validation_x=np.asarray(xv),validation_y=np.asarray(yv),target_frame=data.teacher(first["seed"]))
        np.savez(folder/"initial.npz",**p)
        np.savez(folder/"reference.npz",**geo)
        np.savez(folder/"rates.npz",**rate_values,
            gamma_raw=rate_values["gamma"]/first["input_scale"],
            centers_raw=rate_values["centers"]*first["input_scale"])
        io.snapshot(folder/"step_000000.pkl",state)
    age = int(state["step"][0])
    if age>stop or not np.all(np.asarray(state["step"])==age) or sum(map(len,histories))!=age:
        raise ValueError("State, trace and requested age disagree")
    chunks,publication_seconds = {},[]
    start_age = age

    def validate():
        begin = time.perf_counter()
        values = np.asarray(jax.block_until_ready(validation_function(state["params"])))
        failed = np.asarray(state["failed_at"])
        validation.append(dict(step=age,mse=[float(v) if not f and np.isfinite(v) else None for v,f in zip(values,failed)],
                               seconds=time.perf_counter()-begin))

    def publish():
        begin = time.perf_counter()
        io.snapshot(folder/"latest.pkl",dict(state=state,histories=histories,validation=validation,timings=timings))
        trace = np.concatenate(histories) if histories else np.empty((0,len(rows),len(kernel.TRACE)))
        temporary = folder/"trace.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,values=trace,columns=np.array(kernel.TRACE))
        temporary.replace(folder/"trace.npz")
        io.write_json(folder/"validation.json",validation)
        io.write_json(folder/"timings.json",timings)
        failed = np.asarray(state["failed_at"])
        status = dict(group=first["group"],step=age,failed_at=failed.tolist(),
            train_mse=[float(v) if not f else None for v,f in zip(np.asarray(state["mse"]),failed)],
            latest_validation=validation[-1],
            max_unit_norm_error=float(np.max(abs(np.linalg.norm(np.asarray(state["params"]["u"]),axis=2)-1))))
        io.write_json(folder/"status.json",status)
        if age==data.STEPS or np.all(failed):
            io.write_json(folder/"endpoints.json",endpoints(rows,trace,validation,failed))
        if commit:
            commit()
        publication_seconds.append(time.perf_counter()-begin)
        print(json.dumps(status),flush=True)
        return status

    if age==0 and not validation:
        validate()
    while age<stop and not np.all(np.asarray(state["failed_at"])):
        next_age = min(stop,(age//200+1)*200,*[t for t in data.EARLY if t>age])
        length = next_age-age
        compiling = length not in chunks
        if compiling:
            chunks[length] = kernel.make_chunk(x,y,learned,jnp.asarray(geo["h_ref"]),jnp.asarray(geo["alpha"]),length)
        begin = time.perf_counter()
        state,trace = jax.block_until_ready(chunks[length](state,rates))
        timings.append(dict(start=age,end=next_age,seconds=time.perf_counter()-begin,
                            updates=length,includes_compilation=compiling))
        histories.append(np.asarray(trace))
        age = next_age
        if age%200==0 or age in data.EARLY or age==stop:
            validate()
        if age in data.SNAPSHOT_AGES or age==stop:
            io.snapshot(folder/f"step_{age:06d}.pkl",state)
        if age%5000==0 or age==stop or np.all(np.asarray(state["failed_at"])):
            status = publish()
    if age==start_age:
        status = publish()
    steady = [r["seconds"]/r["updates"] for r in timings if not r["includes_compilation"]]
    summary = dict(**status,new_case_updates=(age-start_age)*len(rows),
        seconds_per_group_update=float(np.median(steady)) if steady else None,
        publication_seconds=sum(publication_seconds),
        endpoints=json.loads((folder/"endpoints.json").read_text()) if (folder/"endpoints.json").exists() else [])
    io.write_json(folder/"summary.json",summary)
    if commit:
        commit()
    return summary


def audit_group(rows,root):
    """One-step batched and disk-resume checks without modifying the benchmark."""
    folder = Path(root)/rows[0]["group"]
    saved = read(folder/"latest.pkl")
    state = jax.tree.map(jnp.asarray,saved["state"])
    if not np.all(np.asarray(state["step"])==1000):
        raise ValueError("Audit the 1k benchmark before production")
    with np.load(folder/"data.npz") as arrays:
        x,y = jnp.asarray(arrays["train_x"]),jnp.asarray(arrays["train_y"])
    with np.load(folder/"reference.npz") as arrays:
        h,alpha = jnp.asarray(arrays["h_ref"]),jnp.asarray(arrays["alpha"])
    with np.load(folder/"rates.npz") as arrays:
        rates = {k:jnp.asarray(arrays[k]) for k in kernel.GROUPS}
    step = kernel.make_chunk(x,y,True,h,alpha,1)
    whole,_ = jax.block_until_ready(step(state,rates))
    single,_ = jax.block_until_ready(step(jax.tree.map(lambda a:a[-1:],state),jax.tree.map(lambda a:a[-1:],rates)))
    differences = []
    for a,b in zip(jax.tree.leaves(single),jax.tree.leaves(jax.tree.map(lambda a:a[-1:],whole))):
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-13)
        differences.append(float(np.max(abs(np.asarray(a)-np.asarray(b)))))
    resumed,_ = step(jax.tree.map(jnp.asarray,read(folder/"latest.pkl")["state"]),rates)
    for a,b in zip(jax.tree.leaves(resumed),jax.tree.leaves(whole)):
        np.testing.assert_array_equal(a,b)
    with np.load(folder/"trace.npz") as archive:
        prefix = array_sha(archive["values"][:1000])
    return dict(group=rows[0]["group"],step=1000,single_batch_max_abs_difference=max(differences),
        disk_resume_bitwise_equal=True,step_state_sha256=sha(folder/"step_001000.pkl"),
        initial_sha256=sha(folder/"initial.npz"),reference_sha256=sha(folder/"reference.npz"),
        rates_sha256=sha(folder/"rates.npz"),trace_prefix_sha256=prefix,device=jax.devices()[0].device_kind)
