"""Single-case Adam→SSBroyden study; capped trajectories require reevaluation."""
from dataclasses import asdict
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import signal
import subprocess
import time
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .optimizers import Recipe, STATUS, make_solver, retain_best


HARD_TARGETS = ("chirp4", "chirp8", "chirp16", "ripple10", "ripple20", "ripple40", "chirp8_ripple20")


def target(name, x):
    functions = {"sine": lambda: jnp.sin(2*jnp.pi*x),
            "sine_mixture": lambda: jnp.sin(2*jnp.pi*x)+.5*jnp.sin(6*jnp.pi*x)+.25*jnp.sin(14*jnp.pi*x),
            "runge": lambda: 1/(1+25*x*x),
            "chirp8_ripple20": lambda: jnp.sin(8*jnp.pi*(x+1)**2)+1e-3*jnp.sin(40*jnp.pi*x)}
    functions.update({f"chirp{a}": lambda a=a: jnp.sin(a*jnp.pi*(x+1)**2) for a in (4,8,16)})
    functions.update({f"ripple{k}": lambda k=k: jnp.sin(2*jnp.pi*x)+1e-3*jnp.sin(2*jnp.pi*k*x)
                      for k in (10,20,40)})
    return functions[name]()


def predict(p, x):
    w = (p.size-1)//3
    return jnp.tanh(x[:, None]*p[:w]+p[w:2*w]) @ p[2*w:3*w]+p[-1]


def problem(name, width, seed, samples, initialization="glorot"):
    grid = jnp.linspace(-1., 1., samples, dtype=jnp.float64)
    labels = target(name, grid)
    if initialization == "glorot":
        # Preserve the historical RNG and physical parameter ordering exactly.
        rng = np.random.default_rng(seed)
        bound = np.sqrt(6/(width+1))
        p = jnp.asarray(np.r_[rng.uniform(-bound, bound, width), np.zeros(width),
                              rng.uniform(-bound, bound, width), 0.], dtype=jnp.float64)
    elif initialization == "lecun_normal":
        # continuous-mlps uses nnx.Linear's LeCun-normal default for both layers.
        # NNX consumes kernel/bias keys in order: hidden kernel 0, readout 2.
        root_key = jax.random.key(seed)
        hidden_key, readout_key = (jax.random.fold_in(root_key, i) for i in (0,2))
        initialize = jax.nn.initializers.lecun_normal()
        p = jnp.concatenate((initialize(hidden_key, (1, width), jnp.float64).ravel(),
                             jnp.zeros(width, dtype=jnp.float64),
                             initialize(readout_key, (width, 1), jnp.float64).ravel(),
                             jnp.zeros(1, dtype=jnp.float64)))
    else:
        raise ValueError("Unknown initialization: "+initialization)
    loss = lambda p: jnp.mean((predict(p, grid)-labels)**2)
    return p, loss, grid, labels


def validation_problem(name, count=8192):
    """Fixed uniform midpoints, separate from the endpoint-inclusive train grid."""
    grid = -1+(jnp.arange(count, dtype=jnp.float64)+.5)*2/count
    labels = target(name, grid)
    return lambda p: jnp.mean((predict(p, grid)-labels)**2), grid, labels


def validation_initial(p, loss):
    f = loss(p)
    return dict(best_x=p, best_f=f, current_f=f, best_kind=jnp.array(0), best_step=jnp.array(0))


def retain_validation(state, x, loss, kind, step):
    f = loss(x)
    updated = retain_best(state, x, f, kind)
    return dict(updated, current_f=f,
                best_step=jnp.where(updated["best_f"] < state["best_f"], step, state["best_step"]))


def digest_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def save_tree(path, state):
    """Array leaves only; reconstruct Lineax static tags from a fresh template."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **{str(i): np.asarray(x) for i, x in enumerate(jax.tree.leaves(state))})
    temporary.replace(path)


def load_tree(path, template):
    expected, structure = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as saved:
        if len(saved.files) != len(expected):
            raise ValueError("Checkpoint structure differs")
        leaves = [saved[str(i)] for i in range(len(expected))]
    if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(leaves, expected)):
        raise ValueError("Checkpoint shape/dtype differs")
    return jax.tree.unflatten(structure, [jnp.asarray(a) for a in leaves])


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def plateau_initial(f):
    return dict(anchor=f, age=jnp.array(0), stage=jnp.array(0))


def plateau_step(p, best, accepted, windows=(10000, 20000, 40000), tolerance=1e-6):
    improved = (p["anchor"]-best) > tolerance*p["anchor"]
    age = p["age"] + accepted
    reached = age >= jnp.asarray(windows)[jnp.minimum(p["stage"], 2)]
    stage = jnp.where(improved, 0, p["stage"] + reached)
    reset = improved | reached
    out = dict(anchor=jnp.where(reset, best, p["anchor"]),
               age=jnp.where(reset, 0, age), stage=stage)
    return out, (stage >= 3) | (best == 0)


def make_chunk(step, windows, tolerance, validation_loss=None, record_history=False):
    @eqx.filter_jit
    def advance(bundle, length):
        def one(bundle):
            old, plateau = bundle[:2]
            st = step(old)
            plateau, done = plateau_step(plateau, st["best_f"], st["steps"]-old["steps"], windows, tolerance)
            st = dict(st, status=jnp.where((st["status"] == 0) & done, 5, st["status"]))
            if validation_loss is None:
                return st, plateau
            validation = jax.lax.cond(st["steps"] > old["steps"],
                lambda v: retain_validation(v, st["x"], validation_loss, 1, st["steps"]),
                lambda v: v, bundle[2])
            current_f = validation["current_f"]
            # Also inspect new training winners from rejected line-search trials.
            trial_winner = (st["best_f"] < old["best_f"]) & jnp.any(st["best_x"] != st["x"])
            validation = jax.lax.cond(trial_winner,
                lambda v: retain_validation(v, st["best_x"], validation_loss, 2, st["steps"]),
                lambda v: v, validation)
            return st, plateau, dict(validation, current_f=current_f)
        if record_history:
            def scan_one(bundle, _):
                old_steps = bundle[0]["steps"]
                attempted = bundle[0]["status"] == 0
                out = jax.lax.cond(bundle[0]["status"] == 0, one, lambda b: b, bundle)
                st, _, val = out
                trace = dict(accepted_updates=st["steps"], train_mse=st["f"],
                             validation_mse=val["current_f"], best_validation_mse=val["best_f"],
                             accepted=st["steps"] > old_steps)
                if "resets" in st:
                    trace.update(attempted=attempted, resets=st["resets"],
                                 failure_code=st["last_failure"],
                                 search_evaluations=st["search_evaluations"],
                                 objective_evaluations=st["calls"], alpha=st["alpha"])
                return out, trace
            return jax.lax.scan(scan_one, bundle, None, length=length)
        return jax.lax.fori_loop(0, length, lambda _, b: jax.lax.cond(b[0]["status"] == 0, one, lambda x: x, b), bundle)
    return advance


def warmup(loss, p, updates, validation_loss=None):
    """Archive best-train handoff and live Adam state independently."""
    tx = optax.adam(1e-3, b1=.9, b2=.999, eps=1e-8, eps_root=0.)
    fg = jax.value_and_grad(loss)
    initial = dict(x=p, opt=tx.init(p), best_x=p, best_f=loss(p), best_kind=jnp.array(0))
    if validation_loss is not None:
        initial["validation"] = validation_initial(p, validation_loss)
    @jax.jit
    def train(state):
        def one(i, st):
            _, g = fg(st["x"])
            delta, opt = tx.update(g, st["opt"], st["x"])
            x = optax.apply_updates(st["x"], delta)
            st = retain_best(st, x, loss(x), 1)
            if validation_loss is not None:
                st = dict(st, validation=retain_validation(st["validation"], x, validation_loss, 3, i+1))
            return dict(st, x=x, opt=opt)
        return jax.lax.fori_loop(0, updates, one, state)
    return train(initial)


def evaluate(p, name, count=8192):
    # Optional post-run grid check; not part of routine training telemetry.
    grid = -1+(jnp.arange(count, dtype=jnp.float64)+.5)*2/count
    errors, targets = [], []
    forward = jax.jit(predict)
    for xs in jnp.array_split(grid, max(1, count//1024)):
        y = np.asarray(target(name, xs))
        errors.append(np.asarray(forward(p, xs))-y); targets.append(y)
    residual, labels = np.concatenate(errors), np.concatenate(targets)
    boundary = np.asarray(forward(p, jnp.array([-1., 1.]))-target(name, jnp.array([-1., 1.])))
    return dict(eval_l2re=float(np.linalg.norm(residual)/np.linalg.norm(labels)),
                eval_mse=float(np.mean(residual**2)), eval_max_abs=float(np.max(np.abs(residual))),
                boundary_max_abs=float(np.max(np.abs(boundary))))


def curve_row(updates, train_mse, validation_mse, best_validation_mse, train_norm, validation_norm):
    """Current train/validation errors use the same parameters and update count."""
    return dict(accepted_updates=int(updates), train_mse=float(train_mse),
                validation_mse=float(validation_mse),
                train_l2re=float(np.sqrt(train_mse/train_norm)),
                validation_l2re=float(np.sqrt(validation_mse/validation_norm)),
                best_validation_mse=float(best_validation_mse),
                best_validation_l2re=float(np.sqrt(best_validation_mse/validation_norm)))


def source_record():
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    files = sorted(Path(__file__).parent.glob("*.py"))
    exported = root/"SOURCE_REVISION"
    from optimistix._solver import zoom
    return dict(commit=exported.read_text().strip() if exported.exists() else git("rev-parse", "HEAD"),
                zoom_sha256=hashlib.sha256(Path(zoom.__file__).read_bytes()).hexdigest(),
                diff="" if exported.exists() else git("diff", "HEAD", "--", str(Path(__file__).parent)),
                files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                packages={k: importlib.metadata.version(k) for k in ["jax", "jaxlib", "optax", "equinox", "optimistix", "numpy"]})


def checkpoint_offset(parent, choice):
    """Recover ancestry from both the historical reset probes and new runs."""
    cfg = json.loads((parent/"config.json").read_text())
    metadata = parent/"recovery-metadata.json"
    prior = json.loads(metadata.read_text())["parent_accepted_updates"] if metadata.exists() else 0
    if choice == "best-validation":
        with np.load(parent/"best-validation.npz") as saved:
            if int(saved["origin"]) == 3:
                return 0  # Adam-selected weights have no SSB updates in their ancestry.
            step = int(saved["origin_step"])
    else:
        step = int(json.loads((parent/"summary.json").read_text())["accepted_updates"])
    return step if "update_offset" in cfg else prior+step


def training_components(handoff, grid, loss, validation_loss, recipe, config, setup=None):
    if config.get("addon_mode", False):
        from .addons import build_training
        return build_training(handoff, grid, loss, validation_loss, recipe,
                              config["objective"], config["coordinates"], config["recovery"], setup)
    state, step = make_solver(loss, handoff, recipe, config.get("source"))
    return state, step, loss, validation_loss, lambda p: p, None


def run(args):
    jax.config.update("jax_enable_x64", True)
    if args.width < 1 or args.samples < 2 or args.validation_samples < 2 or args.chunk < 1 or args.adam_updates < 0:
        raise ValueError("Invalid model, grid, or update dimensions")
    if min(args.plateau_windows) < 1 or args.plateau_tolerance <= 0:
        raise ValueError("Plateau windows and tolerance must be positive")
    if args.update_cap < 1:
        raise ValueError("Update cap must be positive")
    if not 0 < args.c1 < args.c2 < 1 or args.min_step <= 0 or args.scalar_guard <= 0:
        raise ValueError("Invalid search or scalar guards")
    if args.max_search < 1 or not args.min_step <= args.initial_step <= args.max_step or args.curvature < 0:
        raise ValueError("Invalid search limits or curvature guard")
    if args.require_gpu and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Expected exactly one allocated GPU; refusing CPU fallback")
    recipe = Recipe(**{k: getattr(args, k) for k in Recipe.__dataclass_fields__})
    offset = checkpoint_offset(args.reset_from, args.checkpoint_choice) if args.reset_from else 0
    if args.update_offset is not None and args.update_offset != offset:
        raise ValueError(f"Update offset must match checkpoint ancestry ({offset})")
    if offset > args.update_cap:
        raise ValueError("Starting checkpoint already exceeds the update cap")
    addon_mode = args.recovery != "none" or args.coordinates != "physical" or args.objective != "mse"
    p, loss, grid, labels = problem(args.target, args.width, args.seed, args.samples)
    validation_loss, validation_grid, validation_labels = validation_problem(args.target, args.validation_samples)
    root = args.output; root.mkdir(parents=True, exist_ok=True)
    config = dict(target=args.target, width=args.width, seed=args.seed, samples=args.samples,
                  adam_updates=args.adam_updates, recipe=asdict(recipe),
                  validation_samples=args.validation_samples, validation_grid="uniform_midpoints",
                  validation_grid_hash=digest_arrays(validation_grid, validation_labels),
                  curve_schema="current_iterate_per_accepted_update_v1",
                  model_selection="validation_mse",
                  plateau_windows=args.plateau_windows, plateau_tolerance=args.plateau_tolerance,
                  grid_hash=digest_arrays(grid, labels), initialization_hash=digest_arrays(p),
                  parent=str(args.reset_from.resolve()) if args.reset_from else None,
                  handoff_from=str(args.handoff_from.resolve()) if args.handoff_from else None,
                  addon_mode=addon_mode, objective=args.objective, coordinates=args.coordinates,
                  recovery=args.recovery, update_offset=offset, checkpoint_choice=args.checkpoint_choice)
    if (root/"config.json").exists():
        if json.loads((root/"config.json").read_text()) != config:
            raise ValueError("Configuration changed: use a new output directory for a child recipe")
    else:
        write_json(root/"config.json", config)
    provenance = source_record()
    if (root/"source.json").exists():
        previous = json.loads((root/"source.json").read_text())
        if (previous["files"] != provenance["files"] or previous["packages"] != provenance["packages"]
                or previous.get("zoom_sha256") != provenance["zoom_sha256"]):
            raise ValueError("Source/environment changed: create a child run, do not silently resume")
    else:
        write_json(root/"source.json", dict(provenance, device=str(jax.devices()[0])))

    if (root/"handoff.npz").exists():
        with np.load(root/"handoff.npz") as data:
            handoff = jnp.asarray(data["parameters"])
    elif args.handoff_from:
        parent = json.loads((args.handoff_from/"config.json").read_text())
        for field in ("target", "width", "samples", "seed", "adam_updates", "grid_hash", "initialization_hash"):
            if parent[field] != config[field]:
                raise ValueError("Shared Adam handoff must match the physical problem and initialization")
        with np.load(args.handoff_from/"handoff.npz") as data:
            handoff = jnp.asarray(data["parameters"])
        np.savez(root/"handoff.npz", parameters=np.asarray(handoff))
    elif args.reset_from:
        checkpoint = args.reset_from/("best-validation.npz" if args.checkpoint_choice == "best-validation" else "last-model.npz")
        with np.load(checkpoint) as data:
            handoff = jnp.asarray(data["parameters"])
        parent = json.loads((args.reset_from/"config.json").read_text())
        for field in ("target", "width", "samples", "seed", "grid_hash", "validation_grid_hash"):
            if parent[field] != config[field]:
                raise ValueError("A metric-reset fork must retain the parent's physical problem")
        np.savez(root/"handoff.npz", parameters=np.asarray(handoff))
        write_json(root/"parent.json", dict(path=str(args.reset_from.resolve()),
            checkpoint=checkpoint.name, update_offset=offset,
            checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    else:
        adam = warmup(loss, p, args.adam_updates, validation_loss)
        handoff = adam["best_x"]
        save_tree(root/"adam-state.npz", adam)
        save_tree(root/"adam-validation.npz", adam["validation"])
        np.savez(root/"initial.npz", parameters=np.asarray(p))
        np.savez(root/"handoff.npz", parameters=np.asarray(handoff))
    if not np.all(np.isfinite(handoff)) or not np.isfinite(float(loss(handoff))):
        raise ValueError("Nonfinite Adam handoff")
    write_json(root/"handoff-hash.json", dict(sha256=digest_arrays(handoff)))
    setup_path = root/"addon-setup.npz"
    setup = None
    if setup_path.exists():
        with np.load(setup_path) as saved:
            setup = dict(saved)
    state, step, loss, validation_loss, decode, setup = training_components(
        handoff, grid, loss, validation_loss, recipe, dict(config, source=args.source), setup)
    if setup is not None and not setup_path.exists():
        np.savez(setup_path, **setup)
    validation = validation_initial(state["x"], validation_loss)
    adam_validation = root/"adam-validation.npz"
    if args.handoff_from and not adam_validation.exists():
        parent_validation = args.handoff_from/"adam-validation.npz"
        if parent_validation.exists():
            parent_config = json.loads((args.handoff_from/"config.json").read_text())
            if parent_config.get("validation_grid_hash") != config["validation_grid_hash"]:
                raise ValueError("Shared Adam validation grid differs")
            adam_validation.write_bytes(parent_validation.read_bytes())
    if adam_validation.exists():
        # Handoffs archived before per-update logging have no current_f leaf.
        with np.load(adam_validation) as saved:
            old_schema = len(saved.files) == len(jax.tree.leaves(validation))-1
        template = {k:v for k,v in validation.items() if k != "current_f"} if old_schema else validation
        validation = load_tree(adam_validation, template)
        if addon_mode:
            from .addons import encode_parameters
            validation["best_x"] = encode_parameters(validation["best_x"], setup, args.coordinates)
            validation["best_f"] = validation_loss(validation["best_x"])
        validation = retain_validation(validation, state["x"], validation_loss, 0, 0)
    bundle = (state, plateau_initial(state["best_f"]), validation)
    if (root/"state.npz").exists():
        bundle = load_tree(root/"state.npz", bundle)
    advance = make_chunk(step, tuple(args.plateau_windows), args.plateau_tolerance, validation_loss, record_history=True)
    interrupted = [False]
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda *_: interrupted.__setitem__(0, True))
    wandb_run = None
    if args.wandb_mode != "disabled":
        import wandb
        id_path = root/"wandb-id.txt"
        run_id = id_path.read_text().strip() if id_path.exists() else uuid4().hex[:12]
        id_path.write_text(run_id+"\n")
        wandb_run = wandb.init(entity="hazy-research", project="precision-mlps-baselines", id=run_id,
            resume="allow" if args.wandb_mode == "online" else None,
            mode=args.wandb_mode, config=config, dir=str(root),
            # Preserve every local history row; rate-limit batched network uploads.
            settings=wandb.Settings(x_file_stream_transmit_interval=30.0),
            job_type="optimizer-addon" if addon_mode else "baseline",
            tags=["fp64-addons"] if addon_mode else [],
            name=f"{args.target}-w{args.width}-s{args.seed}-{root.name}")
        wandb_run.define_metric("accepted_updates")
        for metric in ("train_l2re", "validation_l2re", "train_mse", "validation_mse",
                       "best_validation_l2re", "best_validation_mse", "resets", "objective_evaluations",
                       "search_evaluations", "alpha"):
            wandb_run.define_metric(metric, step_metric="accepted_updates", step_sync=False)
    started = time.monotonic()
    last_artifact = -float("inf")
    start_step = int(bundle[0]["steps"])
    train_norm, validation_norm = float(jnp.mean(labels**2)), float(jnp.mean(validation_labels**2))
    selected_loss = jax.jit(loss)
    history_path = root/"history.jsonl"
    def log_points(rows):
        with history_path.open("a") as stream:
            for point in rows:
                stream.write(json.dumps(point)+"\n")
                if wandb_run:
                    wandb_run.log(point)
    if not history_path.exists():
        log_points([curve_row(offset+bundle[0]["steps"], bundle[0]["f"], bundle[2]["current_f"],
                              bundle[2]["best_f"], train_norm, validation_norm)])
    while True:
        st = bundle[0]
        points = []
        used = int(st["steps"])-start_step
        resource_stop = interrupted[0] or time.monotonic()-started >= args.seconds
        resource_stop |= args.max_updates is not None and used >= args.max_updates
        cap_reached = offset+int(st["steps"]) >= args.update_cap
        if not resource_stop and not cap_reached and int(st["status"]) == 0:
            length = min(args.chunk, args.update_cap-offset-int(st["steps"]))
            if args.max_updates is not None:
                length = min(length, args.max_updates-used)
            bundle, trace = advance(bundle, length)
            trace = jax.device_get(trace)
            st = bundle[0]
            for i in np.flatnonzero(trace["accepted"]):
                point = curve_row(offset+trace["accepted_updates"][i], trace["train_mse"][i],
                    trace["validation_mse"][i], trace["best_validation_mse"][i], train_norm, validation_norm)
                if addon_mode:
                    point.update({k:float(trace[k][i]) for k in ("resets", "objective_evaluations", "search_evaluations", "alpha")})
                points.append(point)
            if addon_mode:
                with (root/"recovery-events.jsonl").open("a") as events:
                    for i in np.flatnonzero(trace["attempted"] & (trace["failure_code"] != 0)):
                        events.write(json.dumps(dict(accepted_updates=offset+int(trace["accepted_updates"][i]),
                            reason=STATUS[int(trace["failure_code"][i])], resets=int(trace["resets"][i]),
                            search_evaluations=int(trace["search_evaluations"][i]), alpha=float(trace["alpha"][i])))+"\n")
        cap_reached = offset+int(st["steps"]) >= args.update_cap
        stop = resource_stop or cap_reached or int(st["status"]) != 0
        save_tree(root/"state.npz", bundle)
        val = bundle[2]
        selected_train_mse = float(selected_loss(val["best_x"]))
        np.savez(root/"best-validation.npz", parameters=np.asarray(decode(val["best_x"])),
                 validation_mse=np.asarray(val["best_f"]), train_mse=selected_train_mse,
                 origin=np.asarray(val["best_kind"]),
                 origin_step=np.asarray(offset+val["best_step"]))
        np.savez(root/"last-model.npz", parameters=np.asarray(decode(st["x"])))
        outcome = STATUS[int(st["status"])]
        if int(st["status"]) == 5 and float(st["best_f"]) == 0:
            outcome = "zero_train_loss"
        if int(st["status"]) == 0 and resource_stop:
            outcome = "resource_interrupted"
        if int(st["status"]) == 0 and cap_reached:
            outcome = "update_cap_reached"
        row = dict(accepted_updates=offset+int(st["steps"]), segment_accepted_updates=int(st["steps"]),
                   objective_evaluations=int(st["calls"]),
                   train_mse=float(st["f"]), best_train_mse=float(st["best_f"]),
                   best_origin={0:"handoff",1:"accepted",2:"trial"}[int(st["best_kind"])],
                   guards=int(st["guards"]), status=outcome,
                   elapsed_seconds=time.monotonic()-started,
                   update_cap=args.update_cap, reevaluation_required=outcome == "update_cap_reached",
                   plateau_stage=int(bundle[1]["stage"]), plateau_age=int(bundle[1]["age"]))
        row.update(best_validation_mse=float(val["best_f"]),
                   best_validation_l2re=float(jnp.sqrt(val["best_f"]/jnp.mean(validation_labels**2))),
                   validation_samples=args.validation_samples,
                   best_validation_origin={0:"handoff",1:"accepted",2:"train-winning-trial",3:"adam"}[int(val["best_kind"])],
                   best_validation_origin_step=offset+int(val["best_step"]))
        row.update(curve_row(offset+st["steps"], st["f"], val["current_f"], val["best_f"], train_norm, validation_norm))
        if addon_mode:
            row.update(resets=int(st["resets"]), zero_progress_resets=int(st["zero_progress_resets"]),
                       last_failure=STATUS[int(st["last_failure"])], optimization_objective=float(st["objective_f"]))
        row["train_l2re_at_best_validation"] = float(np.sqrt(selected_train_mse/train_norm))
        if int(st["status"]) not in (0, 5):
            np.savez(root/"failure.npz", trial_parameters=np.asarray(decode(st["trial_x"])),
                     trial_mse=np.asarray(st["trial_f"]), curvature=np.asarray(st["curvature"]),
                     alpha=np.asarray(st["alpha"]))
        write_json(root/"summary.json", row)
        log_points(points)
        print(json.dumps(row), flush=True)
        if wandb_run:
            wandb_run.summary.update(row)
            if stop or (args.wandb_mode == "online" and time.monotonic()-last_artifact >= args.artifact_seconds):
                artifact = wandb.Artifact("model-"+wandb_run.id, type="model", metadata=row)
                for file in ("best-validation.npz", "config.json", "source.json", "summary.json"):
                    artifact.add_file(str(root/file))
                model_artifact = wandb_run.log_artifact(artifact, aliases=["best-validation"])
                checkpoint = wandb.Artifact("state-"+wandb_run.id, type="checkpoint")
                for file in ("state.npz", "handoff.npz", "config.json", "source.json", "history.jsonl"):
                    checkpoint.add_file(str(root/file))
                if (root/"failure.npz").exists():
                    checkpoint.add_file(str(root/"failure.npz"))
                for optional in ("addon-setup.npz", "recovery-events.jsonl"):
                    if (root/optional).exists():
                        checkpoint.add_file(str(root/optional))
                state_artifact = wandb_run.log_artifact(checkpoint, aliases=["last-valid"])
                if args.wandb_mode == "online":
                    model_artifact.wait(); state_artifact.wait()
                    write_json(root/"artifacts.json", dict(
                        model=model_artifact.qualified_name, model_digest=model_artifact.digest,
                        state=state_artifact.qualified_name, state_digest=state_artifact.digest))
                last_artifact = time.monotonic()
        if stop:
            break
    if wandb_run:
        wandb_run.finish()
    return row


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--target", choices=["sine", "sine_mixture", "runge"], default="sine")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=4096)
    p.add_argument("--validation-samples", type=int, default=8192)
    p.add_argument("--adam-updates", type=int, default=2000)
    p.add_argument("--plateau-windows", nargs=3, type=int, default=[10000, 20000, 40000])
    p.add_argument("--plateau-tolerance", type=float, default=1e-6)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--max-updates", type=int, help="Per-invocation interruption, never convergence")
    p.add_argument("--update-cap", type=int, default=20000,
                   help="Total accepted SSBroyden updates across resumes; raise only after reevaluation")
    p.add_argument("--seconds", type=float, default=21600)
    p.add_argument("--artifact-seconds", type=float, default=300, help="Upload model/state snapshots while online")
    origin = p.add_mutually_exclusive_group()
    origin.add_argument("--reset-from", type=Path, help="Child run from parent's last valid parameters with fresh metric")
    origin.add_argument("--handoff-from", type=Path, help="Reuse this run's archived Adam handoff")
    p.add_argument("--checkpoint-choice", choices=["last", "best-validation"], default="last")
    p.add_argument("--update-offset", type=int, help="Assert the cumulative SSB ancestry of the selected checkpoint")
    p.add_argument("--objective", choices=["mse", "normalized", "sqrt", "log"], default="mse")
    p.add_argument("--coordinates", choices=["physical", "neighbor", "neighbor-normalized"], default="physical")
    p.add_argument("--recovery", choices=["none", "identity", "gradient-scaled", "diagonal", "eigen"], default="none")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    p.add_argument("--require-gpu", action="store_true")
    for field, default in asdict(Recipe()).items():
        kw = dict(default=default, type=type(default))
        if isinstance(default, bool):
            kw = dict(default=default, action="store_true")
        if field == "implementation":
            kw["choices"] = ["custom", "library"]
        if field == "integration":
            kw["choices"] = ["accepted_step", "pinned"]
        if field == "line_search":
            kw["choices"] = ["legacy", "zoom", "approx-wolfe"]
        p.add_argument("--"+field.replace("_", "-"), **kw)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
