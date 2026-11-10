from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import BFGS, minimize

from experiments.adam_ssbroyden_baselines.addons import build_training
from experiments.adam_ssbroyden_baselines.campaign_run import configuration, components
from experiments.adam_ssbroyden_baselines.optimizers import Recipe, bfgs_update, make_solver
from experiments.adam_ssbroyden_baselines.run import load_tree, problem, save_tree
from experiments.adam_ssbroyden_baselines.stable_pairs import make_pairing

jax.config.update("jax_enable_x64", True)


def test_bfgs_update_matches_scipy_and_secant_equation():
    H = np.array([[2., .1, .2], [.1, 1., .1], [.2, .1, 3.]])
    A = np.array([[3., .2, .1], [.2, 2., .3], [.1, .3, 1.]])
    s = np.array([.3, -.2, .5]); y = A @ s
    reference = BFGS(init_scale=H, min_curvature=0.)
    reference.initialize(3, "inv_hess")
    reference.update(s, y)
    actual, guarded = bfgs_update(jnp.asarray(H), jnp.asarray(s), jnp.asarray(y), Recipe())
    assert not guarded
    np.testing.assert_allclose(actual, reference.get_matrix(), rtol=2e-14, atol=2e-15)
    np.testing.assert_allclose(actual @ y, s, rtol=2e-14, atol=2e-15)
    np.testing.assert_array_equal(actual, actual.T)
    assert np.linalg.eigvalsh(actual).min() > 0


def test_bfgs_tiny_curvature_and_invalid_pairs():
    H = jnp.eye(2)
    s = jnp.array([1e-10, 2e-10]); y = s * jnp.array([2., 3.])
    out, guarded = bfgs_update(H, s, y, Recipe())
    assert not guarded and np.linalg.norm(out-H) > .1
    for other_y, cfg in ((y, Recipe(curvature=1e-16)), (-y, Recipe()),
                         (jnp.zeros(2), Recipe()), (jnp.full(2, jnp.nan), Recipe())):
        out, guarded = bfgs_update(H, s, other_y, cfg)
        assert guarded
        np.testing.assert_array_equal(out, H)


@pytest.mark.parametrize("search", ["legacy", "approx-wolfe"])
def test_bfgs_quadratic_matches_independent_optimizer(search):
    A = np.array([[4., .5, .2], [.5, 2., .1], [.2, .1, 1.]])
    center = np.array([.3, -.7, 1.2]); start = np.array([2., 1., -1.])
    loss = lambda x: .5 * (x-jnp.asarray(center)) @ jnp.asarray(A) @ (x-jnp.asarray(center))
    reference = minimize(lambda x: .5*(x-center) @ A @ (x-center), start,
                         jac=lambda x:A @ (x-center), method="BFGS",
                         options=dict(gtol=1e-12, xrtol=0., maxiter=200))
    st, step = make_solver(loss, jnp.asarray(start), Recipe(update_rule="bfgs", line_search=search))
    for _ in range(100):
        st = step(st)
        if int(st["status"]):break
    np.testing.assert_allclose(st["best_x"], reference.x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(st["g"], jax.grad(loss)(st["x"]), rtol=1e-12, atol=1e-14)


def test_bfgs_failed_search_and_resets_preserve_accepted_state_and_budget():
    loss = lambda x: .5 * jnp.sum(jnp.array([1., 10.])*x*x)
    p = jnp.array([1., 2.])
    cfg = Recipe(update_rule="bfgs", initial_step=1e6, min_step=1e6, max_step=1e6, max_search=1)
    st, step = make_solver(loss, p, cfg)
    failed = step(st)
    assert int(failed["status"]) == 2
    for key in ("x", "g", "f", "steps"):
        np.testing.assert_array_equal(failed[key], st[key])
    np.testing.assert_array_equal(failed["opt"]["H"], st["opt"]["H"])
    st, step, *_ = build_training(p, jnp.linspace(-1., 1., 8), loss, loss, cfg,
                                 recovery="gradient-scaled")
    st = dict(st, steps=jnp.array(17))
    for _ in range(4):st = step(st)
    assert int(st["steps"]) == 17 and int(st["resets"]) == 3 and int(st["status"]) == 2
    np.testing.assert_array_equal(st["x"], p)
    np.testing.assert_array_equal(st["best_x"], p)


def test_bfgs_log_objective_resume_keeps_dense_metric_and_best_validation(tmp_path):
    cfg = configuration(dict(method="bfgs", width=4, samples=16, validation_samples=19,
                             warmup_updates=0, objective="log", evaluation="stable"))
    p, _, grid, _ = problem("sine", 4, 0, 16)
    initial, advance, evaluate, decode, *_ = components(p, cfg, make_pairing(p, grid))
    first, _ = advance(initial, 3)
    save_tree(tmp_path/"state.npz", first)
    restored = load_tree(tmp_path/"state.npz", initial)
    actual, _ = advance(restored, 4)
    expected, _ = advance(first, 4)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(a, b)
    selected = evaluate(decode(actual[2]["best_x"]))
    np.testing.assert_allclose(selected["stable/validation_mse"], actual[2]["best_f"], rtol=2e-14)
    assert actual[0]["opt"]["H"].shape == (13, 13)
    with pytest.raises(ValueError, match="disagrees"):
        configuration(dict(method="bfgs", search=dict(update_rule="ssbroyden")))
    with pytest.raises(ValueError, match="custom dense"):
        make_solver(lambda x:jnp.sum(x*x), p, replace(Recipe(update_rule="bfgs"), implementation="library"))
