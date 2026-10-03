"""Modal entrypoint: benchmark real sweep cells, then resume the 162-case matrix."""
import itertools
import json
from pathlib import Path

import modal

APP_NAME = "precision-mlps-lr-sweep-20k"
RUN = "xavier-20k-v1"
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.11.1", "optax==0.2.8", "numpy==2.5.1", "scipy==1.18.0")
    .env({"JAX_ENABLE_X64":"true", "JAX_PLATFORMS":"cuda", "OPENBLAS_NUM_THREADS":"2"})
    .add_local_python_source("experiments.expD06_fixed_center_scales"))


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results":volume})
def train(width: int, target: str, optimizer: str, stop: int):
    import jax
    from experiments.expD06_fixed_center_scales.lr_sweep_run import run_group
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The sweep requires GPU FP64")
    volume.reload()
    return run_group(width, target, optimizer, Path("/results")/RUN, stop, commit=volume.commit)


@app.local_entrypoint()
def main(phase: str = "benchmark", output: str = "results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k"):
    from experiments.expD06_fixed_center_scales import lr_sweep as sweep
    from experiments.expD06_fixed_center_scales.lr_sweep_run import write_csv, write_json
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination/"manifest.csv", sweep.manifest())
    if phase == "benchmark":
        arguments = [(w,"sine",o,400) for w,o in itertools.product(sweep.WIDTHS, sweep.BASE)]
    elif phase == "run":
        arguments = [(w,t,o,sweep.STEPS) for w,t,o in itertools.product(sweep.WIDTHS,sweep.TARGETS,sweep.BASE)]
    else:
        raise ValueError("phase must be benchmark or run")
    results = []
    for result in train.starmap(arguments, order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json", results)
        print(json.dumps(result), flush=True)
    if phase == "benchmark":
        seconds = sum(r["median_seconds_per_200"] for r in results)*100*3
        # List prices checked 2026-10-02; CPU and requested memory included.
        hourly = 3600*(.001097+2*.0000131+16*.00000222)
        cost = dict(gpu_hours=seconds/3600, ideal_two_gpu_hours=seconds/7200,
                    usd_training_estimate=seconds/3600*hourly,
                    usd_with_20_percent_overhead=1.2*seconds/3600*hourly,
                    pricing_url="https://modal.com/pricing", pricing_checked="2026-10-02",
                    note="Measured batch throughput; assumes target-independent cost, excludes detached CPU analysis")
        write_json(destination/"cost_estimate.json", cost)
        print(json.dumps(cost), flush=True)
