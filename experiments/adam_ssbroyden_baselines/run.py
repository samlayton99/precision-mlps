"""Single-case Adam→SSBroyden study; horizons are resumable interruptions."""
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


def target(name, x):
    return {"sine": lambda: jnp.sin(2*jnp.pi*x),
            "sine_mixture": lambda: jnp.sin(2*jnp.pi*x)+.5*jnp.sin(6*jnp.pi*x)+.25*jnp.sin(14*jnp.pi*x),
            "runge": lambda: 1/(1+25*x*x)}[name]()


def predict(p, x):
    w = (p.size-1)//3
    return jnp.tanh(x[:, None]*p[:w]+p[w:2*w]) @ p[2*w:3*w]+p[-1]


def problem(name, width, seed, samples):
    grid = jnp.linspace(-1., 1., samples, dtype=jnp.float64)
    labels = target(name, grid)
    rng = np.random.default_rng(seed)
    bound = np.sqrt(6/(width+1))
    p = jnp.asarray(np.r_[rng.uniform(-bound, bound, width), np.zeros(width),
                          rng.uniform(-bound, bound, width), 0.], dtype=jnp.float64)
    loss = lambda p: jnp.mean((predict(p, grid)-labels)**2)
    return p, loss, grid, labels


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


def make_chunk(step, windows, tolerance):
    @eqx.filter_jit
    def advance(bundle, length):
        def one(bundle):
            old, plateau = bundle
            st = step(old)
            plateau, done = plateau_step(plateau, st["best_f"], st["steps"]-old["steps"], windows, tolerance)
            st = dict(st, status=jnp.where((st["status"] == 0) & done, 5, st["status"]))
            return st, plateau
        return jax.lax.fori_loop(0, length, lambda _, b: jax.lax.cond(b[0]["status"] == 0, one, lambda x: x, b), bundle)
    return advance


def warmup(loss, p, updates):
    """Archive best-train handoff and live Adam state independently."""
    tx = optax.adam(1e-3, b1=.9, b2=.999, eps=1e-8, eps_root=0.)
    fg = jax.value_and_grad(loss)
    initial = dict(x=p, opt=tx.init(p), best_x=p, best_f=loss(p), best_kind=jnp.array(0))
    @jax.jit
    def train(state):
        def one(_, st):
            _, g = fg(st["x"])
            delta, opt = tx.update(g, st["opt"], st["x"])
            x = optax.apply_updates(st["x"], delta)
            st = retain_best(st, x, loss(x), 1)
            return dict(st, x=x, opt=opt)
        return jax.lax.fori_loop(0, updates, one, state)
    return train(initial)


def evaluate(p, name, count=65536):
    # Chunked evaluation avoids a dense 65k × width allocation.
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


def source_record():
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    files = sorted(Path(__file__).parent.glob("*.py"))
    exported = root/"SOURCE_REVISION"
    return dict(commit=exported.read_text().strip() if exported.exists() else git("rev-parse", "HEAD"),
                diff="" if exported.exists() else git("diff", "HEAD", "--", str(Path(__file__).parent)),
                files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                packages={k: importlib.metadata.version(k) for k in ["jax", "jaxlib", "optax", "equinox", "optimistix", "numpy"]})


def run(args):
    jax.config.update("jax_enable_x64", True)
    if args.width < 1 or args.samples < 2 or args.chunk < 1 or args.adam_updates < 0:
        raise ValueError("Invalid model, grid, or update dimensions")
    if min(args.plateau_windows) < 1 or args.plateau_tolerance <= 0:
        raise ValueError("Plateau windows and tolerance must be positive")
    if not 0 < args.c1 < args.c2 < 1 or args.min_step <= 0 or args.scalar_guard <= 0:
        raise ValueError("Invalid search or scalar guards")
    if args.max_search < 1 or not args.min_step <= args.initial_step <= args.max_step or args.curvature < 0:
        raise ValueError("Invalid search limits or curvature guard")
    if args.require_gpu and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Expected exactly one allocated GPU; refusing CPU fallback")
    recipe = Recipe(**{k: getattr(args, k) for k in Recipe.__dataclass_fields__})
    p, loss, grid, labels = problem(args.target, args.width, args.seed, args.samples)
    root = args.output; root.mkdir(parents=True, exist_ok=True)
    config = dict(target=args.target, width=args.width, seed=args.seed, samples=args.samples,
                  adam_updates=args.adam_updates, recipe=asdict(recipe),
                  plateau_windows=args.plateau_windows, plateau_tolerance=args.plateau_tolerance,
                  grid_hash=digest_arrays(grid, labels), initialization_hash=digest_arrays(p),
                  parent=str(args.reset_from.resolve()) if args.reset_from else None,
                  handoff_from=str(args.handoff_from.resolve()) if args.handoff_from else None)
    if (root/"config.json").exists():
        if json.loads((root/"config.json").read_text()) != config:
            raise ValueError("Configuration changed: use a new output directory for a child recipe")
    else:
        write_json(root/"config.json", config)
    provenance = source_record()
    if (root/"source.json").exists():
        previous = json.loads((root/"source.json").read_text())
        if previous["files"] != provenance["files"] or previous["packages"] != provenance["packages"]:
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
        with np.load(args.reset_from/"last-model.npz") as data:
            handoff = jnp.asarray(data["parameters"])
        parent = json.loads((args.reset_from/"config.json").read_text())
        for field in ("target", "width", "samples", "grid_hash"):
            if parent[field] != config[field]:
                raise ValueError("A metric-reset fork must retain the parent's physical problem")
        np.savez(root/"handoff.npz", parameters=np.asarray(handoff))
        write_json(root/"parent.json", dict(path=str(args.reset_from.resolve()), checkpoint_hash=hashlib.sha256((args.reset_from/"last-model.npz").read_bytes()).hexdigest()))
    else:
        adam = warmup(loss, p, args.adam_updates)
        handoff = adam["best_x"]
        save_tree(root/"adam-state.npz", adam)
        np.savez(root/"initial.npz", parameters=np.asarray(p))
        np.savez(root/"handoff.npz", parameters=np.asarray(handoff))
    if not np.all(np.isfinite(handoff)) or not np.isfinite(float(loss(handoff))):
        raise ValueError("Nonfinite Adam handoff")
    write_json(root/"handoff-hash.json", dict(sha256=digest_arrays(handoff)))
    state, step = make_solver(loss, handoff, recipe, args.source)
    bundle = (state, plateau_initial(state["best_f"]))
    if (root/"state.npz").exists():
        bundle = load_tree(root/"state.npz", bundle)
    advance = make_chunk(step, tuple(args.plateau_windows), args.plateau_tolerance)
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
            mode=args.wandb_mode, config=config, dir=str(root), name=root.name)
    started = time.monotonic()
    start_step = int(bundle[0]["steps"])
    first = True
    while True:
        st = bundle[0]
        used = int(st["steps"])-start_step
        resource_stop = interrupted[0] or time.monotonic()-started >= args.seconds
        resource_stop |= args.max_updates is not None and used >= args.max_updates
        if not resource_stop and int(st["status"]) == 0:
            length = args.chunk
            if args.max_updates is not None:
                length = min(length, args.max_updates-used)
            bundle = advance(bundle, length)
            jax.block_until_ready(bundle)
            st = bundle[0]
        stop = resource_stop or int(st["status"]) != 0
        save_tree(root/"state.npz", bundle)
        np.savez(root/"best-train.npz", parameters=np.asarray(st["best_x"]), train_mse=np.asarray(st["best_f"]), origin=np.asarray(st["best_kind"]))
        np.savez(root/"last-model.npz", parameters=np.asarray(st["x"]))
        outcome = STATUS[int(st["status"])]
        if int(st["status"]) == 5 and float(st["best_f"]) == 0:
            outcome = "zero_train_loss"
        if int(st["status"]) == 0 and resource_stop:
            outcome = "resource_interrupted"
        row = dict(accepted_updates=int(st["steps"]), objective_evaluations=int(st["calls"]),
                   train_mse=float(st["f"]), best_train_mse=float(st["best_f"]),
                   best_origin={0:"handoff",1:"accepted",2:"trial"}[int(st["best_kind"])],
                   guards=int(st["guards"]), status=outcome,
                   elapsed_seconds=time.monotonic()-started,
                   plateau_stage=int(bundle[1]["stage"]), plateau_age=int(bundle[1]["age"]))
        # Logging never selects a checkpoint or alters the stopping decision.
        if first or stop or int(st["steps"]) % 1024 == 0:
            row.update(evaluate(st["best_x"], args.target))
        if int(st["status"]) not in (0, 5):
            np.savez(root/"failure.npz", trial_parameters=np.asarray(st["trial_x"]),
                     trial_mse=np.asarray(st["trial_f"]), curvature=np.asarray(st["curvature"]),
                     alpha=np.asarray(st["alpha"]))
        write_json(root/"summary.json", row)
        with (root/"history.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")
        print(json.dumps(row), flush=True)
        if wandb_run:
            wandb_run.log(row)
            if stop:
                artifact = wandb.Artifact("model-"+wandb_run.id, type="model", metadata=row)
                for file in ("best-train.npz", "config.json", "source.json", "summary.json"):
                    artifact.add_file(str(root/file))
                model_artifact = wandb_run.log_artifact(artifact, aliases=["best-train"])
                checkpoint = wandb.Artifact("state-"+wandb_run.id, type="checkpoint")
                for file in ("state.npz", "handoff.npz", "config.json", "source.json", "history.jsonl"):
                    checkpoint.add_file(str(root/file))
                if (root/"failure.npz").exists():
                    checkpoint.add_file(str(root/"failure.npz"))
                state_artifact = wandb_run.log_artifact(checkpoint, aliases=["last-valid"])
                if args.wandb_mode == "online":
                    model_artifact.wait(); state_artifact.wait()
                    write_json(root/"artifacts.json", dict(
                        model=model_artifact.qualified_name, model_digest=model_artifact.digest,
                        state=state_artifact.qualified_name, state_digest=state_artifact.digest))
        first = False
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
    p.add_argument("--adam-updates", type=int, default=2000)
    p.add_argument("--plateau-windows", nargs=3, type=int, default=[10000, 20000, 40000])
    p.add_argument("--plateau-tolerance", type=float, default=1e-6)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--max-updates", type=int, help="Per-invocation interruption, never convergence")
    p.add_argument("--seconds", type=float, default=21600)
    origin = p.add_mutually_exclusive_group()
    origin.add_argument("--reset-from", type=Path, help="Child run from parent's last valid parameters with fresh metric")
    origin.add_argument("--handoff-from", type=Path, help="Reuse this run's archived Adam handoff")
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
        p.add_argument("--"+field.replace("_", "-"), **kw)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
