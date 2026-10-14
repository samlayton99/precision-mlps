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


@app.local_entrypoint()
def main(phase: str="benchmark", output: str=str(study.ROOT)):
    if phase not in ("benchmark", "discovery", "select", "transfer"):
        raise ValueError(phase)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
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
