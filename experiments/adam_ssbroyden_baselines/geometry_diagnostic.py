"""Separate FP64 fixed-geometry readout diagnostic; never a training handoff."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import lstsq
import wandb

from .run import predict, problem, validation_problem, write_json


def fit_readout(parameters, features, residual, cutoff):
    width = (parameters.size-1)//3
    correction, _, rank, singular = lstsq(np.asarray(features, dtype=np.float64),
        np.asarray(residual, dtype=np.float64), cond=cutoff, lapack_driver="gelsd")
    fitted = np.asarray(parameters).copy()
    fitted[2*width:] += correction
    np.testing.assert_array_equal(fitted[:2*width], parameters[:2*width])
    return fitted, int(rank), singular


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("Use one allocated GPU for the canonical FP64 forward evaluation")
    cfg = json.loads((args.run/"config.json").read_text())
    model_path = args.run/"best-validation.npz"
    with np.load(model_path) as model:
        parameters = np.asarray(model["parameters"])
    if parameters.dtype != np.float64:
        raise ValueError("Expected FP64 weights")
    width = cfg["width"]
    _, loss, grid, labels = problem(cfg["target"], width, cfg["seed"], cfg["samples"])
    val_loss, _, val_labels = validation_problem(cfg["target"], cfg["validation_samples"])
    features = jax.jit(lambda p: jnp.column_stack((
        jnp.tanh(grid[:, None]*p[:width]+p[width:2*width]), jnp.ones(grid.size))))(parameters)
    residual = labels-jax.jit(predict)(parameters, grid)
    evaluate_train, evaluate_val = jax.jit(loss), jax.jit(val_loss)
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostic_config = dict(target=cfg["target"], width=width, seed=cfg["seed"],
        source_run=str(args.run), source_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        dtype="float64", samples=cfg["samples"], validation_samples=cfg["validation_samples"],
        curve_schema="fixed_geometry_diagnostic_v1", diagnostic_only=True, method="SVD readout correction")
    run = wandb.init(entity="hazy-research", project="precision-mlps-baselines",
        group="fp64-geometry-diagnostics", job_type="geometry-diagnostic",
        name=f"geometry-{cfg['target']}-w{width}-s{cfg['seed']}-{args.output.name}",
        tags=["geometry-diagnostic", "excluded-from-training"], config=diagnostic_config,
        dir=str(args.output), settings=wandb.Settings(x_file_stream_transmit_interval=30.0))
    rows, models = [], {}
    for cutoff in (1e-12, 1e-14, 1e-16):
        fitted, rank, singular = fit_readout(parameters, features, residual, cutoff)
        train_mse, val_mse = float(evaluate_train(fitted)), float(evaluate_val(fitted))
        row = dict(cutoff=cutoff, retained_rank=rank, train_mse=train_mse, validation_mse=val_mse,
            train_l2re=float(np.sqrt(train_mse/np.mean(np.asarray(labels)**2))),
            validation_l2re=float(np.sqrt(val_mse/np.mean(np.asarray(val_labels)**2))),
            readout_norm=float(np.linalg.norm(fitted[2*width:])),
            singular_max=float(singular[0]), singular_min=float(singular[-1]))
        rows.append(row); models[str(cutoff)] = fitted
        run.log({"geometry/"+k:v for k,v in row.items()})
    write_json(args.output/"results.json", rows)
    write_json(args.output/"config.json", diagnostic_config)
    np.savez(args.output/"diagnostic-models.npz", **models)
    artifact = wandb.Artifact("geometry-"+run.id, type="geometry-diagnostic", metadata=diagnostic_config)
    for name in ("results.json", "config.json", "diagnostic-models.npz"):
        artifact.add_file(str(args.output/name))
    uploaded = run.log_artifact(artifact); uploaded.wait()
    write_json(args.output/"artifact.json", dict(name=uploaded.qualified_name, run_id=run.id))
    run.finish()
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
