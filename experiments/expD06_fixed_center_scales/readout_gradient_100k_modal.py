"""Run the bounded rate ablation and selected-setting transfer on two H100s."""
import itertools
import json
from pathlib import Path

import modal

from . import readout_gradient_100k as study
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-readout-gradient-100k")


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=2,
              timeout=12*3600, scaledown_window=10, volumes={"/results":volume})
def train(rows: list, stop: int):
    import jax
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("The campaign requires GPU FP64")
    volume.reload()
    return study.run_group(rows, Path("/results")/study.RUN, stop=stop, commit=volume.commit)


@app.local_entrypoint()
def main(phase: str="benchmark", output: str=str(study.ROOT)):
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if phase not in ("benchmark", "discovery", "transfer"):
        raise ValueError(phase)
    selected = json.loads((destination/"selection.json").read_text())["selected"] if phase == "transfer" else None
    rows = study.manifest("transfer" if phase == "transfer" else "discovery", selected)
    groups = [list(values) for _,values in itertools.groupby(rows, key=lambda r:r["group"])]
    if phase == "benchmark":
        groups = [g for g in groups if (g[0]["target"],g[0]["seed"],g[0]["rule"])
                  in (("mixed",0,"ordinary"),("mixed",0,"soft_post"))]
    study.io.write_csv(destination/f"{phase}_manifest.csv", [row for group in groups for row in group])
    results = []
    for result in train.starmap([(g,5000 if phase == "benchmark" else study.STEPS) for g in groups], order_outputs=False):
        results.append(result)
        study.io.write_json(destination/f"{phase}.json", results)
        print(json.dumps({k:v for k,v in result.items() if k != "endpoints"}), flush=True)
    if phase == "discovery":
        choice = study.select_rates([e for r in results for e in r["endpoints"]])
        choice["discovery_results_sha256"] = study.sha(destination/"discovery.json")
        study.io.write_json(destination/"selection.json", choice)
        print(json.dumps(choice), flush=True)
