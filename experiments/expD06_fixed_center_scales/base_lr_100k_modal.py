"""Execute the fixed 120-case rate comparison with at most two H100 workers."""
import itertools
import json
from pathlib import Path

import modal

from . import base_lr_100k as study
from .lr_sweep_run import write_csv, write_json
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-base-lr-100k")


def publisher(folder, stop, commit):
    """Keep 1k files, but synchronize the volume only at 5k and terminal ages."""
    last = None

    def publish():
        nonlocal last
        status = json.loads((folder/"status.json").read_text())
        age = status["step"]
        if age != last and (age % 5000 == 0 or age == stop or all(status["failed_at"])):
            commit()
            last = age
    return publish


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results": volume})
def train(target: str, seed: int, base_lr: float, stop: int):
    import jax
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The study requires GPU FP64")
    volume.reload()
    kwargs = dict(output=Path("/results")/study.RUN,
        center_origin=Path("/results")/study.prior.ORIGIN,
        phase_origin=Path("/results")/study.prior.RUN, commit=volume.commit)
    if base_lr == .001:
        study.run_group(target,seed,base_lr,stop=study.STEPS,reused=True,**kwargs)
    folder = kwargs["output"]/study.group_name(target,seed,base_lr)
    kwargs["commit"] = publisher(folder,stop,volume.commit)
    return study.run_group(target,seed,base_lr,stop=stop,**kwargs)


@app.local_entrypoint()
def main(phase: str="benchmark", output: str="results/checkpoint_D_optimizers/expD06_fixed_center_scales/base_lr_100k"):
    if phase not in ("benchmark","run"):
        raise ValueError("phase must be benchmark or run")
    destination = Path(output)
    destination.mkdir(parents=True,exist_ok=True)
    write_csv(destination/"manifest.csv",study.manifest())
    arguments = [("runge",0,.001,20400),("five_sine",0,.003,400)] if phase=="benchmark" else [
        (name,seed,rate,study.STEPS) for name,seed,rate in itertools.product(study.TARGETS,(0,1),study.BASE_RATES)]
    results = []
    for result in train.starmap(arguments,order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json",results)
        print(json.dumps(result),flush=True)
    if phase=="benchmark":
        fresh = next(r for r in results if "five_sine" in r["group"])
        resumed = next(r for r in results if "runge" in r["group"])
        compute = fresh["median_seconds_per_200"]*(24*100000+2*100000)/200
        compute += resumed["median_seconds_per_200"]*4*80000/200
        io = fresh["median_checkpoint_seconds"]*26*20 + resumed["median_checkpoint_seconds"]*4*16
        estimate = dict(compute_gpu_seconds=compute, checkpoint_seconds_estimate=io,
            ideal_two_worker_seconds=(compute+io)/2,
            note="Rough estimate using one short checkpoint and 5k synchronization; omits growing serialization cost, startup, analysis and completed-case imports. Includes 26 fresh and 4 resumed batches.")
        write_json(destination/"throughput_estimate.json",estimate)
        print(json.dumps(estimate),flush=True)
