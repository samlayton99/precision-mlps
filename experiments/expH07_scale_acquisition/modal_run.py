"""Bounded Modal execution; selection and transfer consume saved discovery evidence."""
import json
from pathlib import Path

import modal

from experiments.expD06_fixed_center_scales.phase_space_100k_modal import image as previous_image, volume
from experiments.expD06_fixed_center_scales.lr_sweep_run import write_csv, write_json
from . import data, study

image = previous_image.add_local_python_source("experiments.expH07_scale_acquisition")
app = modal.App("precision-mlps-scale-direction-100k")


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results":volume})
def train(rows: list, stop: int):
    import jax
    from .run import run_group
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The campaign requires GPU FP64")
    volume.reload()
    return run_group(rows, Path("/results")/study.RUN, stop, volume.commit)


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=1,
              timeout=1200, scaledown_window=10, volumes={"/results":volume})
def audit():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from . import kernel, run
    volume.reload()
    records = []
    for direction in study.DIRECTIONS:
        rows = [r for r in study.manifest() if r["seed"] == 0 and r["rate_c"] == .001 and r["direction"] == direction]
        folder = Path("/results")/study.RUN/rows[0]["group"]
        saved = run.read(folder/"latest.pkl")
        state = jax.tree.map(jnp.asarray, saved["state"])
        if not np.all(np.asarray(state["step"]) == 5000):
            raise ValueError("Run the benchmark audit before discovery advances it")
        with np.load(folder/"data.npz") as arrays:
            x,y = jnp.asarray(arrays["train_x"]),jnp.asarray(arrays["train_y"])
        step = kernel.make_chunk(x,y,direction == "learned",1)
        rc,rg = [jnp.array([r[k] for r in rows]) for k in ("rate_c","rate_gamma")]
        whole,_ = jax.block_until_ready(step(state,rc,rg))
        index = 2
        single,_ = jax.block_until_ready(step(jax.tree.map(lambda a:a[index:index+1],state),rc[index:index+1],rg[index:index+1]))
        differences = []
        for a,b in zip(jax.tree.leaves(single),jax.tree.leaves(jax.tree.map(lambda a:a[index:index+1],whole))):
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)
            differences.append(float(np.max(abs(np.asarray(a)-np.asarray(b)))))
        loaded = jax.tree.map(jnp.asarray,run.read(folder/"latest.pkl")["state"])
        resumed,_ = jax.block_until_ready(step(loaded,rc,rg))
        for a,b in zip(jax.tree.leaves(resumed),jax.tree.leaves(whole)):
            np.testing.assert_array_equal(a,b)
        records.append(dict(direction=direction,step=5000,single_batch_max_abs_difference=max(differences),
                            disk_resume_bitwise_equal=True,latest_sha256=run.sha(folder/"latest.pkl"),
                            trace_sha256=run.sha(folder/"trace.npz"),device=jax.devices()[0].device_kind))
    return records


@app.local_entrypoint()
def main(phase: str="benchmark", output: str=str(study.ROOT)):
    if phase not in ("benchmark", "audit", "discovery", "select", "transfer"):
        raise ValueError(phase)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if phase == "audit":
        write_json(root/"benchmark_audit.json",audit.remote())
        return
    if phase == "select":
        evidence = json.loads((root / "discovery.json").read_text())
        selected = study.select([r for group in evidence for r in group["endpoints"]])
        path = root / "selection.json"
        if path.exists() and json.loads(path.read_text()) != selected:
            raise ValueError("Refusing to replace a different frozen selection")
        write_json(path, selected)
        print(json.dumps(selected), flush=True)
        return
    selection = json.loads((root / "selection.json").read_text()) if phase == "transfer" else None
    rows = study.manifest("transfer" if phase == "transfer" else "discovery", selection)
    if phase == "benchmark":
        rows = [r for r in rows if r["seed"] == 0 and r["rate_c"] == .001]
    if not rows:
        write_json(root / f"{phase}.json", [])
        return
    write_csv(root / f"{phase}_manifest.csv", rows)
    write_json(root / f"{phase}_manifest.json", rows)
    stop = 5000 if phase == "benchmark" else data.STEPS
    results = []
    for result in train.starmap([(group, stop) for group in study.groups(rows)], order_outputs=False):
        results.append(result)
        write_json(root / f"{phase}.json", results)
        print(json.dumps(result), flush=True)
    if phase == "benchmark":
        seconds = sum(r["seconds_per_group_update"] * data.STEPS * 6 for r in results)
        write_json(root / "throughput_estimate.json", dict(discovery_training_gpu_seconds=seconds,
            ideal_two_gpu_seconds=seconds/2, note="Training estimate; compilation, publication and analysis reported separately"))
