"""Twelve matched checkpoint rescues: two evaluators and six descent recipes."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import signal
import tempfile
import time
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np

from .addons import build_training
from .curvature_rescue import make_rescue_solver
from .optimizers import Recipe, STATUS
from .run import (curve_row, digest_arrays, load_tree, make_chunk, plateau_initial, predict,
                  problem, save_tree, source_record, validation_initial, validation_problem, write_json)
from .stable_pairs import make_pairing, paired_predict

PARENT = "hazy-research/precision-mlps-baselines/model-3225b95d5193:v3"
METRICS = ("train_mse", "validation_mse", "train_l2re", "validation_l2re")


def finite_scalar(value):
    value = float(value)
    return value if np.isfinite(value) else None


def cases():
    recipes = [dict(method="ssbroyden", cutoff=0., relative=True),
               dict(method="gradient", cutoff=0., relative=True)]
    recipes += [dict(method="low-curvature", cutoff=t, relative=True) for t in (1e-6, 1e-10, 1e-14)]
    recipes += [dict(method="low-curvature", cutoff=1e-16, relative=False)]
    return [dict(evaluation=evaluation, **recipe) for evaluation in ("standard", "stable") for recipe in recipes]


def case_name(case):
    suffix = "" if case["method"] != "low-curvature" else (
        "-"+("relative" if case["relative"] else "absolute")+f"-{case['cutoff']:g}")
    return case["evaluation"]+"-"+case["method"]+suffix


def components(parameters, config, pairing):
    _, _, grid, labels = problem(config["target"], config["width"], config["seed"], config["samples"])
    _, val_grid, val_labels = validation_problem(config["target"], config["validation_samples"])
    forwards = dict(standard=predict, stable=lambda p, x: paired_predict(p, x, pairing))
    losses = {key: (lambda p, forward=forward: jnp.mean((forward(p, grid)-labels)**2))
              for key, forward in forwards.items()}
    validations = {key: (lambda p, forward=forward: jnp.mean((forward(p, val_grid)-val_labels)**2))
                   for key, forward in forwards.items()}
    norm, val_norm = float(jnp.mean(labels**2)), float(jnp.mean(val_labels**2))
    loss, validation = losses[config["evaluation"]], validations[config["evaluation"]]
    if config["method"] == "ssbroyden":
        state, step, *_ = build_training(parameters, grid, loss, validation, Recipe(),
                                          recovery="gradient-scaled")
    else:
        state, step = make_rescue_solver(loss, parameters, config["method"],
                                         config["cutoff"], config["relative"])
    bundle = (state, plateau_initial(state["f"]), validation_initial(parameters, validation))
    advance = make_chunk(step, (10000, 20000, 40000), 1e-6, validation, record_history=True)

    @jax.jit
    def evaluate(p):
        out = {}
        for key in forwards:
            f, vf = losses[key](p), validations[key](p)
            out.update({key+"/train_mse": f, key+"/validation_mse": vf,
                        key+"/train_l2re": jnp.sqrt(f/norm), key+"/validation_l2re": jnp.sqrt(vf/val_norm)})
        return out
    return bundle, advance, evaluate, norm, val_norm


def run(args):
    jax.config.update("jax_enable_x64", True)
    if args.require_gpu and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Expected one allocated GPU; refusing CPU fallback")
    case = cases()[args.index]
    root = args.root/case_name(case)
    root.mkdir(parents=True, exist_ok=True)
    if args.parent_path:
        parent = args.parent_path
    else:
        import wandb
        parent = Path(wandb.Api().artifact(PARENT).download(root=str(root/"parent")))
    parent_config = json.loads((parent/"config.json").read_text())
    model_path = parent/"best-validation.npz"
    with np.load(model_path) as saved:
        parameters = jnp.asarray(saved["parameters"])
        offset = int(saved["origin_step"])
    if parameters.dtype != jnp.float64 or not np.all(np.isfinite(parameters)):
        raise ValueError("Expected finite FP64 parent parameters")
    config = dict(case, **{k:parent_config[k] for k in ("target", "width", "seed", "samples", "validation_samples")},
        parent_artifact=PARENT if not args.parent_path else str(parent.resolve()), update_offset=offset,
        parent_model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), additional_update_cap=args.updates,
        curve_schema="current_iterate_per_accepted_update_v1", selection_evaluator=case["evaluation"],
        objective="mse", recipe=asdict(Recipe()), recovery="gradient-scaled" if case["method"] == "ssbroyden" else "none",
        hessian_batch_size=16, line_search_step_norm=[1e-16, 1e2], line_search_points=15, line_search_refinements=3,
        validation_grid="uniform_midpoints")
    source = source_record()
    if args.resume_from:
        previous = json.loads((args.resume_from/"config.json").read_text())
        for key, value in config.items():
            if key != "additional_update_cap" and previous[key] != value:
                raise ValueError("Continuation changes numerical configuration: "+key)
        old_source = json.loads((args.resume_from/"source.json").read_text())
        numerical = ("addons.py", "optimizers.py", "run.py", "stable_pairs.py", "curvature_rescue.py")
        if any(old_source["files"][k] != source["files"][k] for k in numerical):
            raise ValueError("Continuation changes numerical kernels")
        if any(old_source[k] != source[k] for k in ("packages", "zoom_sha256")):
            raise ValueError("Continuation changes numerical environment")
        config["resume_from"] = str(args.resume_from.resolve())
        config["resume_state_sha256"] = hashlib.sha256((args.resume_from/"state.npz").read_bytes()).hexdigest()
    if (root/"config.json").exists() and json.loads((root/"config.json").read_text()) != config:
        raise ValueError("Changed rescue configuration; use a new output directory")
    write_json(root/"config.json", config)
    if (root/"source.json").exists() and json.loads((root/"source.json").read_text()) != source:
        raise ValueError("Changed source/environment; do not silently resume")
    write_json(root/"source.json", source)
    _, _, grid, labels = problem(config["target"], config["width"], config["seed"], config["samples"])
    if "grid_hash" in parent_config and digest_arrays(grid, labels) != parent_config["grid_hash"]:
        raise ValueError("Training grid differs from parent")
    if args.resume_from and not (root/"pairing.npz").exists():
        (root/"pairing.npz").write_bytes((args.resume_from/"pairing.npz").read_bytes())
    if (root/"pairing.npz").exists():
        with np.load(root/"pairing.npz") as saved:
            pairing = dict(saved)
    else:
        pairing = make_pairing(parameters, grid)
        np.savez(root/"pairing.npz", **pairing)
    if not (root/"handoff.npz").exists():
        np.savez(root/"handoff.npz", parameters=np.asarray(parameters))
    bundle, advance, evaluate, norm, val_norm = components(parameters, config, pairing)
    if (root/"state.npz").exists():
        bundle = load_tree(root/"state.npz", bundle)
    elif args.resume_from:
        bundle = load_tree(args.resume_from/"state.npz", bundle)
        if int(bundle[0]["steps"]) > args.updates:
            raise ValueError("Continuation already exceeds its cumulative update cap")
    initial = {k:float(v) for k,v in evaluate(parameters).items()}
    write_json(root/"initial.json", dict(initial, pair_count=len(pairing["pairs"]), parent_update=offset))
    stopped = [False]
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    started, first_step_seconds = time.monotonic(), None
    starting_step = int(bundle[0]["steps"])
    wb = None
    if args.wandb_mode != "disabled":
        import wandb
        id_path = root/"wandb-id.txt"
        run_id = id_path.read_text().strip() if id_path.exists() else uuid4().hex[:12]
        id_path.write_text(run_id+"\n")
        wb = wandb.init(entity="hazy-research", project="precision-mlps-baselines", id=run_id,
            resume="allow", mode=args.wandb_mode, config=config, dir=str(root),
            name="sine-w512-s1-rescue-"+case_name(case), group=args.group,
            job_type="optimizer-rescue", tags=["fp64-rescue"],
            settings=wandb.Settings(x_file_stream_transmit_interval=30.0))
        wb.define_metric("accepted_updates")
        for key in (*METRICS, "best_validation_l2re", "resets", "objective_evaluations", "alpha",
                    "hessian_evaluations", "gradient_norm", "projected_norm", "retained_modes",
                    "cutoff_value", "hessian_asymmetry", "step_seconds"):
            wb.define_metric(key, step_metric="accepted_updates", step_sync=False)
        for key in initial:
            wb.define_metric("selected/"+key, step_metric="accepted_updates", step_sync=False)
        wb.summary.update({"initial/"+k:v for k,v in initial.items()})
    history = root/"history.jsonl"

    def log(points):
        with history.open("a") as stream:
            for point in points:
                stream.write(json.dumps(point)+"\n")
                if wb:
                    wb.log(point)

    if not history.exists():
        selected_initial = {k:float(v) for k,v in evaluate(bundle[2]["best_x"]).items()}
        log([dict(curve_row(offset+bundle[0]["steps"], bundle[0]["f"], bundle[2]["current_f"], bundle[2]["best_f"], norm, val_norm),
                  **{"selected/"+k:v for k,v in selected_initial.items()})])
    while True:
        st = bundle[0]
        resource_stop = stopped[0] or time.monotonic()-started >= args.seconds
        used = int(st["steps"])-starting_step
        resource_stop |= args.max_updates is not None and used >= args.max_updates
        points, step_seconds = [], 0.
        if not resource_stop and st["status"] == 0 and st["steps"] < args.updates:
            length = min(10 if case["method"] == "ssbroyden" else 1, args.updates-int(st["steps"]))
            if args.max_updates is not None:
                length = min(length, args.max_updates-used)
            tick = time.monotonic()
            bundle, trace = advance(bundle, length)
            trace = jax.device_get(trace)
            step_seconds = time.monotonic()-tick
            if first_step_seconds is None:
                first_step_seconds = step_seconds
            st = bundle[0]
            for i in np.flatnonzero(trace["accepted"]):
                point = curve_row(offset+trace["accepted_updates"][i], trace["train_mse"][i],
                    trace["validation_mse"][i], trace["best_validation_mse"][i], norm, val_norm)
                if "resets" in trace:
                    point.update({k:float(trace[k][i]) for k in ("resets", "objective_evaluations", "alpha")})
                else:
                    point.update({k:float(st[k]) for k in ("hessian_evaluations", "gradient_norm", "projected_norm",
                        "retained_modes", "cutoff_value", "hessian_asymmetry", "alpha")})
                    point.update(objective_evaluations=int(st["calls"]), step_seconds=step_seconds)
                points.append(point)
            if "failure_code" in trace:
                with (root/"recovery-events.jsonl").open("a") as stream:
                    for i in np.flatnonzero(trace["attempted"] & (trace["failure_code"] != 0)):
                        stream.write(json.dumps(dict(accepted_updates=offset+int(trace["accepted_updates"][i]),
                            reason=STATUS[int(trace["failure_code"][i])], resets=int(trace["resets"][i])))+"\n")
        capped = int(st["steps"]) >= args.updates
        stop = resource_stop or capped or int(st["status"]) != 0
        val = bundle[2]
        selected = {k:float(v) for k,v in evaluate(val["best_x"]).items()}
        primary = case["evaluation"]
        save_tree(root/"state.npz", bundle)
        np.savez(root/"best-validation.npz", parameters=np.asarray(val["best_x"]),
            train_mse=selected[primary+"/train_mse"], validation_mse=np.asarray(val["best_f"]),
            origin_step=offset+int(val["best_step"]))
        outcome = STATUS[int(st["status"])]
        if int(st["status"]) == 0:
            outcome = "update_cap_reached" if capped else ("resource_interrupted" if resource_stop else "active")
        if float(st["best_f"]) == 0:
            outcome = "zero_train_loss"
        row = dict(curve_row(offset+st["steps"], st["f"], val["current_f"], val["best_f"], norm, val_norm),
            status=outcome, additional_updates=int(st["steps"]), update_cap=offset+args.updates,
            reevaluation_required=capped, best_validation_origin_step=offset+int(val["best_step"]),
            objective_evaluations=int(st["calls"]), elapsed_seconds=time.monotonic()-started,
            first_step_seconds=first_step_seconds, last_chunk_seconds=step_seconds, selected=selected)
        if "resets" in st:
            row.update(resets=int(st["resets"]), zero_progress_resets=int(st["zero_progress_resets"]))
        else:
            row.update({k:finite_scalar(st[k]) for k in ("hessian_evaluations", "gradient_norm", "projected_norm",
                "retained_modes", "cutoff_value", "hessian_asymmetry")})
            np.savez(root/"spectrum-last.npz", eigenvalues=np.asarray(st["spectrum"]),
                     gradient_coefficients=np.asarray(st["gradient_coefficients"]))
        write_json(root/"summary.json", row)
        if points:
            points[-1].update({"selected/"+k:v for k,v in selected.items()})
        log(points)
        if wb:
            wb.summary.update(row)
        if stop or first_step_seconds == step_seconds or int(st["steps"]) % 10 == 0:
            print(json.dumps(row), flush=True)
        if stop:
            break
    if wb:
        artifact = wandb.Artifact("model-"+wb.id, type="model", metadata=row)
        for filename in ("best-validation.npz", "pairing.npz", "config.json", "source.json", "summary.json", "initial.json"):
            artifact.add_file(str(root/filename))
        model = wb.log_artifact(artifact, aliases=["best-validation"])
        artifact = wandb.Artifact("state-"+wb.id, type="checkpoint")
        for filename in ("state.npz", "handoff.npz", "pairing.npz", "config.json", "source.json", "history.jsonl"):
            artifact.add_file(str(root/filename))
        for filename in ("spectrum-last.npz", "recovery-events.jsonl"):
            if (root/filename).exists():
                artifact.add_file(str(root/filename))
        state = wb.log_artifact(artifact, aliases=["last-valid"])
        model.wait(); state.wait()
        write_json(root/"artifacts.json", dict(model=model.qualified_name, state=state.qualified_name))
        wb.finish()
    return row


def verify(root, download=True):
    jax.config.update("jax_enable_x64", True)
    if download and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Verify the uploaded FP64 model on one allocated GPU")
    with tempfile.TemporaryDirectory() as tmp:
        model = state = root
        if download:
            import wandb
            ids = json.loads((root/"artifacts.json").read_text())
            api = wandb.Api()
            model = Path(api.artifact(ids["model"]).download(root=str(Path(tmp)/"model")))
            state = Path(api.artifact(ids["state"]).download(root=str(Path(tmp)/"state")))
            for filename in ("best-validation.npz", "pairing.npz", "config.json", "source.json"):
                if (model/filename).read_bytes() != (root/filename).read_bytes():
                    raise ValueError("Downloaded model differs: "+filename)
            for filename in ("pairing.npz", "config.json", "source.json"):
                if (state/filename).read_bytes() != (model/filename).read_bytes():
                    raise ValueError("Model/state metadata differ: "+filename)
        if json.loads((model/"source.json").read_text()) != source_record():
            raise ValueError("Artifact verification requires its recorded source/environment")
        cfg = json.loads((model/"config.json").read_text())
        with np.load(state/"handoff.npz") as saved:
            parameters = jnp.asarray(saved["parameters"])
        with np.load(model/"pairing.npz") as saved:
            pairing = dict(saved)
        template, advance, evaluate, *_ = components(parameters, cfg, pairing)
        with np.load(model/"best-validation.npz") as saved:
            actual = {k:float(v) for k,v in evaluate(jnp.asarray(saved["parameters"])).items()}
            for metric in ("train_mse", "validation_mse"):
                recorded = float(saved[metric])
                bound = 128*np.finfo(float).eps*np.sqrt(recorded)+128*np.finfo(float).eps**2
                np.testing.assert_allclose(actual[cfg["evaluation"]+"/"+metric], recorded, rtol=1e-8, atol=bound)
        restored, local = load_tree(state/"state.npz", template), load_tree(root/"state.npz", template)
        for a,b in zip(jax.tree.leaves(restored), jax.tree.leaves(local)):
            np.testing.assert_array_equal(a,b)
        for a,b in zip(jax.tree.leaves(advance(restored, 1)), jax.tree.leaves(advance(local, 1))):
            np.testing.assert_array_equal(a,b)
        result = dict(verified=True, selected=actual)
        if download:
            result.update(ids)
        write_json(root/"verification.json", result)
        print(json.dumps(result), flush=True)
        return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--index", type=int, choices=range(12), default=0)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--seconds", type=float, default=3000.)
    p.add_argument("--max-updates", type=int)
    p.add_argument("--parent-path", type=Path)
    p.add_argument("--resume-from", type=Path, help="New child retaining an identical recipe's complete optimizer state")
    p.add_argument("--group", default="fp64-stable-hessian-screen")
    p.add_argument("--wandb-mode", choices=["online", "disabled"], default="online")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--verify", type=Path)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.verify:
        verify(args.verify)
    else:
        if args.root is None or args.updates < 1 or args.seconds <= 0:
            raise SystemExit("Provide --root and positive update/time limits")
        run(args)
