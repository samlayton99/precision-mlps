"""Reevaluate the best-validation artifact, with optional grid/80-digit audits."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np

from .run import problem, evaluate, validation_problem


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact", type=Path, help="Directory containing config.json and best-validation.npz")
    p.add_argument("--audit-points", type=int, default=0, help="Optional additional uniform grid; disabled by default")
    p.add_argument("--mp-points", type=int, default=0, help="80-digit diagnostic midpoint grid size")
    args = p.parse_args()
    jax.config.update("jax_enable_x64", True)
    cfg = json.loads((args.artifact/"config.json").read_text())
    with np.load(args.artifact/"best-validation.npz") as data:
        parameters = data["parameters"]
        recorded = float(data["validation_mse"])
    _, loss, _, _ = problem(cfg["target"], cfg["width"], cfg["seed"], cfg["samples"])
    validation_loss, _, _ = validation_problem(cfg["target"], cfg["validation_samples"])
    report = dict(recorded_validation_mse=recorded,
                  recomputed_validation_mse=float(jax.jit(validation_loss)(jnp.asarray(parameters))),
                  recomputed_train_mse=float(jax.jit(loss)(jnp.asarray(parameters))))
    if args.audit_points:
        report.update(audit_points=args.audit_points, **evaluate(jnp.asarray(parameters), cfg["target"], args.audit_points))
    if args.mp_points:
        with mp.workdps(80):
            w = cfg["width"]; params = [mp.mpf(float(x)) for x in parameters]
            total, norm = mp.mpf(0), mp.mpf(0)
            for i in range(args.mp_points):
                x = -1+(mp.mpf(i)+mp.mpf('.5'))*2/args.mp_points
                y = {"sine": lambda: mp.sin(2*mp.pi*x),
                     "sine_mixture": lambda: mp.sin(2*mp.pi*x)+mp.sin(6*mp.pi*x)/2+mp.sin(14*mp.pi*x)/4,
                     "runge": lambda: 1/(1+25*x*x)}[cfg["target"]]()
                prediction = params[-1]+mp.fsum(params[2*w+j]*mp.tanh(params[j]*x+params[w+j]) for j in range(w))
                total += (prediction-y)**2; norm += y*y
            report.update(mp_l2re=str(mp.sqrt(total/norm)), mp_points=args.mp_points, mp_digits=80)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
