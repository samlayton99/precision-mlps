"""Run seed-1 fixed centers, then the paired moving-center matrix on Modal."""
import itertools
import json
from pathlib import Path

import modal

RUN = "center-wiggle-20k-v1"
app = modal.App("precision-mlps-center-wiggle-20k")
volume = modal.Volume.from_name("precision-mlps-lr-sweep-20k", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.11.1", "optax==0.2.8", "numpy==2.5.1", "scipy==1.18.0")
    .env({"JAX_ENABLE_X64":"true", "JAX_PLATFORMS":"cuda", "OPENBLAS_NUM_THREADS":"2"})
    .add_local_python_source("experiments.expD06_fixed_center_scales"))


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results":volume})
def train(width: int, target: str, optimizer: str, seed: int, factor: str, stop: int):
    import jax
    from experiments.expD06_fixed_center_scales.lr_sweep_run import run_group
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The sweep requires GPU FP64")
    volume.reload()
    return run_group(width, target, optimizer, Path("/results")/RUN, stop,
                     commit=volume.commit, seed=seed, center_factor=factor)


@app.local_entrypoint()
def main(phase: str = "fixed", output: str = "results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k"):
    from experiments.expD06_fixed_center_scales import lr_sweep as sweep
    from experiments.expD06_fixed_center_scales.lr_sweep_run import write_csv, write_json
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    cases = sweep.manifest((0,1), tuple(sweep.CENTER_POWERS))
    for case in cases:
        case["reused"] = case["seed"] == 0 and case["center_factor"] == "frozen"
    write_csv(destination/"manifest.csv", cases)
    if phase == "fixed":
        arguments = [(w,t,o,1,"frozen",sweep.STEPS)
                     for w,t,o in itertools.product(sweep.WIDTHS,sweep.TARGETS,sweep.BASE)]
    elif phase == "benchmark":
        arguments = [(w,"sine",o,0,"one",400) for w,o in itertools.product(sweep.WIDTHS,sweep.BASE)]
    elif phase == "centers":
        arguments = [(w,t,o,s,f,sweep.STEPS) for w,t,o,s,f in itertools.product(
            sweep.WIDTHS,sweep.TARGETS,sweep.BASE,(0,1),("h","sqrt_h","one"))]
    else:
        raise ValueError("phase must be fixed, benchmark, or centers")
    results = []
    for result in train.starmap(arguments, order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json", results)
        print(json.dumps(result), flush=True)
    if phase == "benchmark":
        seconds = sum(r["median_seconds_per_200"] for r in results)*100*3*2*3
        estimate = dict(moving_training_gpu_hours=seconds/3600,
            ideal_two_gpu_hours=seconds/7200,
            note="Extrapolates the six 400-step moving-center batches to 972 cases; excludes startup, I/O, compilation and CPU analysis")
        write_json(destination/"throughput_estimate.json", estimate)
        print(json.dumps(estimate), flush=True)
