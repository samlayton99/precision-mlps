"""Two-worker Modal launch of the declared 200 fresh trajectories."""
import json
from pathlib import Path

import modal

from experiments.expD06_fixed_center_scales.phase_space_100k_modal import image as previous_image, volume
from experiments.expD06_fixed_center_scales.lr_sweep_run import write_json, write_csv
from . import data, study

image = previous_image.add_local_python_source("experiments.expH07_scale_acquisition",
                                              "experiments.expH08_construction_scale_acquisition")
app = modal.App("precision-mlps-construction-scale-directions")


@app.function(image=image,gpu="H100",cpu=2,memory=16384,max_containers=2,
              timeout=12*3600,scaledown_window=10,volumes={"/results":volume})
def train(rows:list,stop:int,audit:bool=False):
    import jax
    from . import run
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The campaign requires GPU FP64")
    volume.reload()
    root = Path("/results")/study.RUN
    if audit:
        return run.audit_group(rows,root)
    return run.run_group(rows,root,stop,volume.commit)


@app.local_entrypoint()
def main(phase:str="benchmark",output:str=str(study.ROOT)):
    if phase not in ("benchmark","audit","run",*study.STAGES):
        raise ValueError(phase)
    root = Path(output)
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/"manifest.json",study.manifest())
    write_csv(root/"manifest.csv",study.manifest())
    rows = study.benchmark_rows() if phase in ("benchmark","audit") else study.manifest(None if phase=="run" else phase)
    stop = 1000 if phase in ("benchmark","audit") else data.STEPS
    results = []
    for result in train.starmap([(group,stop,phase=="audit") for group in study.groups(rows)],order_outputs=False):
        results.append(result)
        write_json(root/("benchmark_retention.json" if phase=="audit" else f"{phase}.json"),results)
        print(json.dumps(result),flush=True)
    if phase == "benchmark":
        speeds = {r["group"].split("_")[0]:r["seconds_per_group_update"] for r in results}
        counts = {stage:len(study.groups(study.manifest(stage))) for stage in study.STAGES}
        seconds = data.STEPS*sum(counts[s]*speeds["width" if s=="width" else "main"] for s in counts)
        write_json(root/"throughput_estimate.json",dict(training_gpu_seconds=seconds,
            ideal_two_gpu_seconds=seconds/2,group_counts=counts,
            note="Training estimate; reproduction uses a conservative main-group cost; validation, compilation, checkpointing and refits are additional"))
