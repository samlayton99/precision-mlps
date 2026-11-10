import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.curvature_rescue import hessian_matrix, make_rescue_solver
from experiments.adam_ssbroyden_baselines.run import save_tree, load_tree
from experiments.adam_ssbroyden_baselines.stable_pairs import make_pairing, paired_predict

jax.config.update("jax_enable_x64", True)


def test_batched_hessian_includes_residual_curvature_and_matches_hvp():
    p = jnp.array([.2, -.4, .7, 1.1, -.8])
    y = jnp.array([1., 2., -1., .3, .9])
    loss = lambda x: jnp.mean((x*x-y)**2)
    H, asymmetry = jax.jit(lambda x: hessian_matrix(loss, x, batch_size=3))(p)
    expected = jnp.diag((12*p*p-4*y)/p.size)
    np.testing.assert_allclose(H, expected, rtol=1e-14, atol=1e-15)
    assert H[0, 0] < 0 and asymmetry < 1e-14  # A Gauss-Newton approximation fails this check.
    v = jnp.arange(1., 6.)
    np.testing.assert_allclose(H@v, jax.jvp(jax.grad(loss), (p,), (v,))[1], rtol=1e-14)


def test_stable_evaluator_batched_hessian_matches_direct_ad():
    p = jnp.asarray(np.random.default_rng(1).normal(size=10))
    grid = jnp.linspace(-1., 1., 17)
    pairing = make_pairing(p, grid)
    loss = lambda x: jnp.mean((paired_predict(x, grid, pairing)-jnp.sin(grid))**2)
    H, asymmetry = jax.jit(lambda x: hessian_matrix(loss, x))(p)
    np.testing.assert_allclose(H, jax.hessian(loss)(p), rtol=1e-12, atol=1e-13)
    assert asymmetry < 1e-12


def test_projected_step_uses_low_modes_without_inverting_tiny_eigenvalues():
    loss = lambda p: p[0]**2+1e-8*p[1]**2
    state, step = make_rescue_solver(loss, jnp.array([0., 1.]), "low-curvature", cutoff=1e-6)
    out = step(state)
    assert out["steps"] == 1 and out["status"] == 0 and out["retained_modes"] == 1
    assert out["x"][0] == 0 and out["f"] < 1e-12
    assert out["calls"] == 62 and out["hessian_evaluations"] == 1


def test_empty_subspace_preserves_parameters_and_reports_no_descent():
    state, step = make_rescue_solver(lambda p: jnp.sum(p*p), jnp.ones(3),
                                   "low-curvature", cutoff=1e-30, relative=False)
    out = step(state)
    assert out["status"] == 4 and out["steps"] == 0
    np.testing.assert_array_equal(out["x"], state["x"])
    assert jnp.all(jnp.isfinite(out["g"]))


def test_nonfinite_trials_and_unrepresentable_steps_are_not_accepted():
    loss = lambda p: jnp.where(jnp.max(jnp.abs(p)) < 2, jnp.sum(p*p), jnp.inf)
    state, step = make_rescue_solver(loss, jnp.ones(2), "gradient")
    out = step(state)
    assert out["steps"] == 1 and jnp.isfinite(out["f"]) and out["f"] < state["f"]
    loss = lambda p: jnp.sum((p-1e20-1.)**2)
    state, step = make_rescue_solver(loss, jnp.array([1e20]), "gradient")
    out = step(state)
    assert out["steps"] == 0 and out["status"] == 3


def test_nonfinite_derivatives_preserve_the_last_finite_model():
    state, step = make_rescue_solver(lambda p: 1+jnp.sqrt(p[0]), jnp.zeros(1), "low-curvature")
    out = step(state)
    assert out["status"] == 1 and out["steps"] == 0 and out["best_f"] == 1
    np.testing.assert_array_equal(out["x"], state["x"])


@pytest.mark.parametrize("method", ["gradient", "low-curvature"])
def test_exact_rescue_state_resume(tmp_path, method):
    loss = lambda p: jnp.sum((p*p-1.)**2)
    state, step = make_rescue_solver(loss, jnp.array([.3, -.6, 1.8]), method, cutoff=2.)
    state = step(state)
    save_tree(tmp_path/"state.npz", state)
    restored = load_tree(tmp_path/"state.npz", state)
    for actual, expected in zip(jax.tree.leaves(step(restored)), jax.tree.leaves(step(state))):
        np.testing.assert_array_equal(actual, expected)
