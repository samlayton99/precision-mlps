"""Download immutable pilot artifacts and verify model/state in a fresh process."""
import argparse
import json
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import wandb

from .optimizers import Recipe, make_solver
from .run import load_tree, plateau_initial, problem


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    jax.config.update("jax_enable_x64", True)
    ids = json.loads((args.run/"artifacts.json").read_text())
    api = wandb.Api()
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(api.artifact(ids["model"]).download(root=str(Path(tmp)/"model")))
        state_dir = Path(api.artifact(ids["state"]).download(root=str(Path(tmp)/"state")))
        for file in ("best-train.npz", "config.json", "source.json"):
            if (model/file).read_bytes() != (args.run/file).read_bytes():
                raise ValueError("Downloaded model differs: "+file)
        cfg = json.loads((model/"config.json").read_text())
        _, loss, _, _ = problem(cfg["target"], cfg["width"], cfg["seed"], cfg["samples"])
        with np.load(model/"best-train.npz") as saved:
            f = float(jax.jit(loss)(jnp.asarray(saved["parameters"])))
            recorded = float(saved["train_mse"])
        # Fused residual arithmetic has an O(eps * residual) loss uncertainty.
        bound = 128*np.finfo(float).eps*np.sqrt(recorded)+128*np.finfo(float).eps**2
        np.testing.assert_allclose(f, recorded, rtol=1e-8, atol=bound)
        with np.load(state_dir/"handoff.npz") as saved:
            handoff = jnp.asarray(saved["parameters"])
        st, step = make_solver(loss, handoff, Recipe(**cfg["recipe"]), args.source)
        template = (st, plateau_initial(st["best_f"]))
        downloaded = load_tree(state_dir/"state.npz", template)
        local = load_tree(args.run/"state.npz", template)
        for a, b in zip(jax.tree.leaves(downloaded), jax.tree.leaves(local)):
            np.testing.assert_array_equal(a, b)
        # Compare one continuation from the valid state; failure flags are evidence.
        for a, b in zip(jax.tree.leaves(step(downloaded[0])), jax.tree.leaves(step(local[0]))):
            np.testing.assert_array_equal(a, b)
        print(json.dumps(dict(verified=True, model=ids["model"], state=ids["state"], train_mse=f)))


if __name__ == "__main__":
    main()
