from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.lbfgs import (
    LBFGSRecipe, empty_memory, inverse_product, store_pair, make_lbfgs_solver)
from experiments.adam_ssbroyden_baselines.optimizers import Recipe
from experiments.adam_ssbroyden_baselines.run import save_tree, load_tree

jax.config.update("jax_enable_x64", True)


def test_two_loop_matches_dense_inverse_with_wrapped_history():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(4,4)); A = A.T @ A+np.eye(4)
    memory = empty_memory(jnp.zeros(4), 3)
    pairs = []
    for _ in range(5):
        s = rng.normal(size=4); y = A @ s
        memory, good = store_pair(memory, jnp.array(s), jnp.array(y), 1e-32)
        assert good
        pairs.append((s,y))
    H = np.eye(4)
    for s,y in pairs[-3:]:
        rho = 1/(s@y)
        V = np.eye(4)-rho*np.outer(s,y)
        H = V @ H @ V.T+rho*np.outer(s,s)
    g = rng.normal(size=4)
    np.testing.assert_allclose(inverse_product(jnp.array(g), memory, 1.), H@g, rtol=2e-14, atol=2e-15)
    bad, good = store_pair(memory, jnp.ones(4), -jnp.ones(4), 0.)
    assert not good
    for a,b in zip(jax.tree.leaves(memory), jax.tree.leaves(bad)):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("search", ["legacy", "zoom", "approx-wolfe"])
def test_lbfgs_tiny_objective_and_resume(tmp_path, search):
    loss = lambda x:1e-24*jnp.sum(jnp.array([1.,2.,7.,10.])*(x-1.)**2)
    cfg = LBFGSRecipe(history_size=3, search=Recipe(line_search=search,curvature=1e-50))
    initial, step = make_lbfgs_solver(loss, jnp.zeros(4), cfg)
    state = initial
    for _ in range(24):
        if int(state["status"]):
            break
        state = step(state)
    assert state["best_f"] < initial["f"]*1e-8
    assert state["steps"] > 0 and state["opt"]["filled"] > 0
    save_tree(tmp_path/"state.npz",state)
    resumed = load_tree(tmp_path/"state.npz",initial)
    for a,b in zip(jax.tree.leaves(step(state)),jax.tree.leaves(step(resumed))):
        np.testing.assert_array_equal(a,b)


def test_failed_search_keeps_evaluated_live_model_and_bounds_resets():
    cfg = LBFGSRecipe(history_size=2, reset_on_failure=False,
                      search=Recipe(line_search="zoom", initial_step=1e4, max_search=1))
    initial, step = make_lbfgs_solver(lambda x:jnp.sum(x*x), jnp.ones(4), cfg)
    out = step(initial)
    assert out["status"] == 2 and out["steps"] == 0
    np.testing.assert_array_equal(out["x"],initial["x"])
    initial, step = make_lbfgs_solver(lambda x:jnp.sum(x*x), jnp.ones(4), replace(cfg,reset_on_failure=True))
    state = initial
    for _ in range(4):
        state = step(state)
    assert state["status"] == 2 and state["steps"] == 0
    assert state["resets"] == 3 and state["zero_progress_resets"] == 3
