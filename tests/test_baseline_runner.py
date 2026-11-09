import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.optimizers import Recipe, make_solver
from experiments.adam_ssbroyden_baselines.run import (load_tree, save_tree, plateau_initial,
    plateau_step, make_chunk, problem, warmup, predict, parser, run)

jax.config.update("jax_enable_x64", True)


def test_plateau_requires_all_windows_and_reopens_on_improvement():
    p = plateau_initial(jnp.array(1e-40))
    for _ in range(13):
        p, done = plateau_step(p, jnp.array(1e-40), 1, (2, 4, 8))
        assert not done
    p, done = plateau_step(p, jnp.array(1e-40), 1, (2, 4, 8))
    assert done
    p, done = plateau_step(p, jnp.array(1e-41), 1, (2, 4, 8))
    assert not done and p["stage"] == 0 and p["age"] == 0


@pytest.mark.parametrize("implementation", ["custom", "library"])
def test_exact_resume_including_plateau_and_best(tmp_path, implementation):
    source = os.environ.get("SSBROYDEN_SOURCE")
    if implementation == "library" and not source:
        pytest.skip("SSBROYDEN_SOURCE unavailable")
    p, loss, _, _ = problem("sine", 4, 0, 32)
    adam = warmup(loss, p, 20)
    st, step = make_solver(loss, adam["best_x"], Recipe(implementation=implementation), source)
    bundle = st, plateau_initial(st["best_f"])
    advance = make_chunk(step, (10, 20, 40), 1e-6)
    first = advance(bundle, 3)
    save_tree(tmp_path/"state.npz", first)
    restored = load_tree(tmp_path/"state.npz", bundle)
    a, b = advance(first, 5), advance(restored, 5)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(loss(a[0]["best_x"]), a[0]["best_f"], rtol=1e-12)


def test_grid_and_full_affine_parameter_map():
    p, loss, grid, labels = problem("runge", 8, 3, 4096)
    assert p.size == 25 and grid.size == 4096
    assert float(grid[0]) == -1 and float(grid[-1]) == 1
    expected = np.tanh(np.asarray(grid)[:, None]*p[:8]+p[8:16]) @ p[16:24]+p[-1]
    np.testing.assert_allclose(predict(p, grid), expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(loss(p), np.mean((expected-labels)**2), rtol=1e-14)


def test_runner_interrupt_resume_and_portable_model(tmp_path):
    args = parser().parse_args(["--output", str(tmp_path), "--width", "4", "--samples", "32",
                               "--adam-updates", "20", "--max-updates", "3", "--wandb-mode", "disabled"])
    first = run(args)
    assert first["status"] == "resource_interrupted" and first["accepted_updates"] == 3
    second = run(args)
    assert second["accepted_updates"] == 6
    with np.load(tmp_path/"best-train.npz") as saved:
        _, loss, _, _ = problem("sine", 4, 0, 32)
        np.testing.assert_allclose(loss(jnp.asarray(saved["parameters"])), saved["train_mse"], rtol=1e-12)
    args.samples = 64
    with pytest.raises(ValueError, match="Configuration changed"):
        run(args)
