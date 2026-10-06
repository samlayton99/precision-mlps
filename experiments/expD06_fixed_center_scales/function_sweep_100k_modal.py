"""Execute the fixed 64-trajectory function study with at most two H100s."""
import json
from pathlib import Path

import modal

from . import function_sweep_100k as study
from .base_lr_100k_modal import publisher
from .lr_sweep_run import write_csv, write_json
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-function-sweep-100k")


@app.function(image=image,gpu="H100",cpu=2,memory=16384,max_containers=2,
              timeout=12*3600,scaledown_window=10,volumes={"/results":volume})
def train(target: str, seed: int, stop: int, completed: bool):
    import jax
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The study requires GPU FP64")
    volume.reload()
    output = Path("/results")/study.RUN
    origins = {run:Path("/results")/run for run in (study.base.RUN,study.prior.RUN,study.prior.ORIGIN)}
    publish = publisher(output/study.group_name(target,seed,completed),stop,volume.commit)
    return study.run_group(target,seed,output,origins,stop,publish,completed=completed)


@app.local_entrypoint()
def main(phase: str="benchmark", output: str="results/checkpoint_D_optimizers/expD06_fixed_center_scales/function_sweep_100k"):
    if phase not in ("benchmark","run"):
        raise ValueError("phase must be benchmark or run")
    destination = Path(output)
    destination.mkdir(parents=True,exist_ok=True)
    rows = study.manifest()
    write_csv(destination/"manifest.csv",rows)
    if phase == "benchmark":
        arguments = [("chirp",0,400,False),("sine",0,20400,False)]
    else:
        groups = {r["group"]:(r["target"],r["seed"],study.STEPS,r["resume_from"]==study.STEPS) for r in rows}
        arguments = sorted(groups.values(),key=lambda a:not a[-1])
    results = []
    for result in train.starmap(arguments,order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json",results)
        print(json.dumps(result),flush=True)
    if phase == "benchmark":
        fresh = next(r for r in results if "chirp" in r["group"])
        resumed = next(r for r in results if "sine" in r["group"])
        compute = fresh["median_seconds_per_200"]*24*100000/200
        compute += resumed["median_seconds_per_200"]*2*80000/200
        io = fresh["median_checkpoint_seconds"]*24*20+resumed["median_checkpoint_seconds"]*2*16
        write_json(destination/"throughput_estimate.json",dict(compute_gpu_seconds=compute,
            checkpoint_seconds_estimate=io,ideal_two_worker_seconds=(compute+io)/2,
            note="Short benchmark estimate. Counts 24 fresh and 2 continued training batches; treats the two single-case batches as pairs. Excludes compilation, growing serialization cost, completed-case imports and CPU analysis."))
