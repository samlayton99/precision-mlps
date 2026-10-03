"""Resumable nine-prescription batches; training artifacts only, no report prose."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import core, lr_sweep as sweep

CHUNK = 200
SNAPSHOTS = (0, 1000, 5000, 10000, 20000)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_hash():
    return hashlib.sha256(b"".join(Path(module.__file__).read_bytes()
                                   for module in (core, sweep))).hexdigest()


def snapshot(path, state):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(jax.device_get(state), stream, protocol=5)
    temporary.replace(path)


def group_name(width, name, optimizer, seed=0, center_factor="frozen"):
    base = f"W{width}_{name}_{optimizer}"
    return base if seed == 0 and center_factor == "frozen" else f"{base}_s{seed}_centers_{center_factor}"


def center_diagnostics(g, centers):
    displacement = (np.asarray(centers)-g.centers)/g.h
    spacing = np.diff(np.sort(centers))/g.h
    result = dict(center_net_over_h_rms=float(np.sqrt(np.mean(displacement**2))),
        center_max_displacement_over_h=float(np.max(np.abs(displacement))),
        center_adjacent_inversions=int(np.sum(np.diff(centers) <= 0)),
        initial_core_outside_fraction=float(np.mean(np.abs(centers[g.core]) > 1.)))
    for q, value in zip((0,5,50,95,100), np.percentile(spacing,[0,5,50,95,100])):
        result[f"center_spacing_over_h_q{q}"] = float(value)
    for region, mask in g.masks.items():
        result[f"{region}_center_net_over_h_rms"] = float(np.sqrt(np.mean(displacement[mask]**2)))
    return result


def diagnostics(g, state, initial_gamma):
    p = jax.device_get(state["params"])
    failed = np.asarray(state["failed_at"])
    records = []
    for i, (prescription, _, _) in enumerate(sweep.PRESCRIPTIONS):
        if failed[i]:
            continue
        c, gamma = p["c"][i], p["gamma"][i]
        lam = g.h*gamma
        row = dict(step=int(state["step"][i]), prescription=prescription,
                   bias=float(c[0]), gamma_rms=float(np.sqrt(np.mean(gamma**2))),
                   lambda_net_rms=float(np.sqrt(np.mean((lam-g.h*initial_gamma)**2))),
                   mean_abs_c=float(np.mean(np.abs(c[1:]))))
        centers = p["centers"][i] if "centers" in p else g.centers
        row.update(center_diagnostics(g, centers))
        row["center_path_over_h"] = float(state["center_path_over_h"][i]) if "centers" in p else 0.
        for quantile, value in zip((0, 25, 50, 75, 100), np.percentile(np.abs(lam), [0,25,50,75,100])):
            row[f"abs_lambda_q{quantile}"] = float(value)
        for region, mask in g.masks.items():
            values = c[1:][mask]
            row[f"{region}_c_rms"] = float(np.sqrt(np.mean(values**2)))
            row[f"{region}_mean_abs_c_over_alpha"] = float(np.mean(np.abs(values)/g.alpha[1:][mask]))
        records.append(row)
    return records


def run_group(width, name, optimizer, output, stop=sweep.STEPS, commit=None,
              samples_per_cell=16, seed=0, center_factor="frozen"):
    if stop <= 0 or stop > sweep.STEPS or stop % CHUNK:
        raise ValueError("Stop must be a positive multiple of 200, at most 20,000")
    output = Path(output)
    folder = output/group_name(width, name, optimizer, seed, center_factor)
    folder.mkdir(parents=True, exist_ok=True)
    g, params, x, y = sweep.setup(width, name, samples_per_cell, seed, center_factor)
    rows = [r for r in sweep.manifest((seed,), (center_factor,))
            if (r["width"], r["target"], r["optimizer"]) == (width, name, optimizer)]
    configuration = dict(cases=rows, samples_per_cell=samples_per_cell, source_sha256=source_hash())
    pairs = [sweep.rates(g, optimizer, p[0]) for p in sweep.PRESCRIPTIONS]
    rc, rg = map(jnp.asarray, zip(*pairs))
    rt = jnp.full(len(rows), sweep.center_rate(g, optimizer, center_factor))
    if (folder/"latest.pkl").exists():
        if json.loads((folder/"configuration.json").read_text()) != configuration:
            raise ValueError("Existing run has different configuration or numerical source")
        with (folder/"latest.pkl").open("rb") as stream:
            saved = pickle.load(stream)
        state = jax.tree.map(jnp.asarray, saved["state"])
        histories, monitors, timings = saved["histories"], saved["monitors"], saved["timings"]
    else:
        initial = sweep.initial_state(params, x, y, g.centers)
        state = jax.tree.map(lambda a: jnp.stack([a]*len(rows)), initial)
        histories, timings = [], []
        monitors = diagnostics(g, state, np.asarray(params["gamma"]))
        write_json(folder/"configuration.json", configuration)
        write_json(folder/"environment.json", dict(python=platform.python_version(),
            packages={p: importlib.metadata.version(p) for p in ("jax","jaxlib","optax","numpy","scipy")},
            devices=[str(d) for d in jax.devices()], device_kind=jax.devices()[0].device_kind))
        write_csv(folder/"cases.csv", rows)
        np.savez(folder/"initial.npz", c=np.asarray(params["c"]), gamma=np.asarray(params["gamma"]),
                 centers=g.centers, alpha=g.alpha, rate_c=np.asarray(rc), rate_gamma=np.asarray(rg),
                 rate_center=np.asarray(rt))
        snapshot(folder/"step_00000.pkl", state)
    chunk = sweep.make_chunk(optimizer, g, x, y, CHUNK)
    start = int(state["step"][0])
    for age in range(start, stop, CHUNK):
        began = time.perf_counter()
        state, trace = chunk(state, rc, rg, rt if "centers" in params else None)
        state, trace = jax.block_until_ready((state, trace))
        seconds = time.perf_counter()-began
        histories.append(np.asarray(trace))
        timings.append(dict(start=age, end=age+CHUNK, seconds=seconds,
                            includes_compilation=(age == start)))
        monitors.extend(diagnostics(g, state, np.asarray(params["gamma"])))
        if age+CHUNK in SNAPSHOTS:
            snapshot(folder/f"step_{age+CHUNK:05d}.pkl", state)
        if (age+CHUNK) % 1000 == 0 or age+CHUNK == stop:
            snapshot(folder/"latest.pkl", dict(state=state, histories=histories,
                                               monitors=monitors, timings=timings))
            with (folder/"trace.tmp").open("wb") as stream:
                np.savez_compressed(stream, values=np.concatenate(histories), columns=np.array(sweep.trace_columns(params)))
            (folder/"trace.tmp").replace(folder/"trace.npz")
            write_json(folder/"monitors.json", monitors)
            write_json(folder/"timings.json", timings)
            status = dict(group=folder.name, step=age+CHUNK,
                          failed_at=np.asarray(state["failed_at"]).tolist(),
                          current_mse=[float(v) if f == 0 else None
                                       for v,f in zip(state["mse"], state["failed_at"])])
            write_json(folder/"status.json", status)
            if commit:
                commit()
            print(json.dumps(status), flush=True)
    if start >= stop:
        status = json.loads((folder/"status.json").read_text())
    steady = [t["seconds"] for t in timings if not t["includes_compilation"]]
    status["median_seconds_per_200"] = float(np.median(steady)) if steady else None
    status["training_seconds"] = sum(t["seconds"] for t in timings)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=sweep.WIDTHS, default=256)
    parser.add_argument("--target", choices=sweep.TARGETS, default="sine")
    parser.add_argument("--optimizer", choices=sweep.BASE, default="gd")
    parser.add_argument("--stop", type=int, default=sweep.STEPS)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--center-factor", choices=sweep.CENTER_POWERS, default="frozen")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"manifest.csv", sweep.manifest((args.seed,), (args.center_factor,)))
    if not args.manifest_only:
        run_group(args.width, args.target, args.optimizer, args.output, args.stop,
                  seed=args.seed, center_factor=args.center_factor)


if __name__ == "__main__":
    main()
