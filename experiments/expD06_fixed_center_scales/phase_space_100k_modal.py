"""Run the bounded 16-trajectory continuation study on two Modal H100s."""
import itertools
import json
from pathlib import Path

import modal

from . import phase_space_100k as study
from .lr_sweep_run import write_csv, write_json

app = modal.App("precision-mlps-phase-space-100k")
volume = modal.Volume.from_name("precision-mlps-lr-sweep-20k", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.11.1", "optax==0.2.8", "numpy==2.5.1", "scipy==1.18.0")
    .env({"JAX_ENABLE_X64": "true", "JAX_PLATFORMS": "cuda", "OPENBLAS_NUM_THREADS": "2"})
    .add_local_python_source("experiments.expD06_fixed_center_scales"))


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results": volume})
def train(target: str, seed: int, stop: int):
    import jax
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The study requires GPU FP64")
    volume.reload()
    return study.run_group(target, seed, Path("/results")/study.RUN,
                           Path("/results")/study.ORIGIN, stop, commit=volume.commit)


@app.local_entrypoint()
def main(phase: str = "benchmark", output: str = "results/checkpoint_D_optimizers/expD06_fixed_center_scales/phase_space_100k"):
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination/"manifest.csv", study.manifest())
    if phase == "benchmark":
        arguments = [("runge", 0, 20400), ("five_sine", 0, 400)]
    elif phase == "run":
        arguments = [(name, seed, study.STEPS) for name, seed in itertools.product(study.TARGETS, (0, 1))]
    else:
        raise ValueError("phase must be benchmark or run")
    results = []
    for result in train.starmap(arguments, order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json", results)
        print(json.dumps(result), flush=True)
    if phase == "benchmark":
        seconds = sum(r["median_seconds_per_200"] * (80000 if "runge" in r["group"] else 100000)/200*4
                      for r in results)
        estimate = dict(training_gpu_seconds=seconds, ideal_two_gpu_seconds=seconds/2,
            note="Excludes startup, compilation, checkpoint I/O and analysis; benchmark states are retained")
        write_json(destination/"throughput_estimate.json", estimate)
        print(json.dumps(estimate), flush=True)
