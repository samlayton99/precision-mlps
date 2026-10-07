"""Execute the two predeclared tapers with at most two H100 workers."""
import itertools
import json
from pathlib import Path

import modal

from . import cosine_readout_100k as study
from .base_lr_100k_modal import publisher
from .lr_sweep_run import write_csv, write_json
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-cosine-readout-100k")


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results": volume})
def train(target: str, seed: int, arm: str, stop: int):
    import jax
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The study requires GPU FP64")
    volume.reload()
    output = Path("/results")/study.RUN
    publish = publisher(output/study.group_name(target, seed, arm), stop, volume.commit)
    return study.run_group(target, seed, arm, output, Path("/results")/study.controls.RUN,
                           stop=stop, commit=publish)


@app.local_entrypoint()
def main(phase: str="benchmark", output: str=str(study.ROOT)):
    if phase not in ("benchmark", "run"):
        raise ValueError("phase must be benchmark or run")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination/"manifest.csv", study.manifest())
    arguments = [("chirp", 0, "early", 400), ("chirp", 0, "late", 50400)] if phase == "benchmark" else [
        (name, seed, arm, study.STEPS) for name, seed, arm in itertools.product(study.TARGETS, (0, 1), study.BOUNDS)]
    results = []
    for result in train.starmap(arguments, order_outputs=False):
        results.append(result)
        write_json(destination/f"{phase}.json", results)
        print(json.dumps(result), flush=True)
