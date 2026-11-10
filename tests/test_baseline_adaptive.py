from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.adam_ssbroyden_baselines.adaptive import (
    AdaptiveRecipe, make_adaptive_solver, unpack, pack, muon_direction,
    soap_initial, soap_direction, project, refresh_bases)
from experiments.adam_ssbroyden_baselines.run import save_tree, load_tree

jax.config.update("jax_enable_x64", True)


def test_physical_layers_and_adam_match_optax():
    x = jnp.arange(10, dtype=jnp.float64)/10
    np.testing.assert_array_equal(pack(unpack(x)), x)
    assert [a.shape for a in unpack(x)] == [(3,1),(3,),(1,3),(1,)]
    loss = lambda p:jnp.sum((p-.3)**2)
    cfg = AdaptiveRecipe(eps=1e-32)
    state, step = make_adaptive_solver(loss, x, cfg)
    tx = optax.adam(cfg.learning_rate, b1=cfg.b1, b2=cfg.b2, eps=cfg.eps)
    opt = tx.init(x)
    for _ in range(5):
        updates, opt = tx.update(jax.grad(loss)(x), opt, x)
        x = optax.apply_updates(x, updates)
        state = step(state)
        np.testing.assert_allclose(state["x"], x, rtol=1e-14, atol=1e-16)


def test_tiny_gradients_reveal_epsilon_floor_and_zero_gradient_stops():
    loss = lambda p:1e-30*jnp.sum((p-1)**2)
    cfg = AdaptiveRecipe(eps=1e-8)
    large, step = make_adaptive_solver(loss, jnp.zeros(4), cfg)
    large = step(large)
    small, step = make_adaptive_solver(loss, jnp.zeros(4), replace(cfg, eps=1e-32))
    small = step(small)
    assert jnp.linalg.norm(small["x"]) > 1e20*jnp.linalg.norm(large["x"])
    zero, step = make_adaptive_solver(lambda p:jnp.sum(p*p), jnp.zeros(4), cfg)
    assert step(zero)["status"] == 3


def test_muon_rank_one_matches_scalar_polynomial_and_keeps_fp64():
    g = jnp.array([[1e-20],[-2e-20],[3e-20]])
    cfg = AdaptiveRecipe(method="muon", eps=1e-32, polar_refinements=2)
    actual, momentum = muon_direction(g, jnp.zeros_like(g), cfg)
    u = np.asarray(g)*(1-cfg.muon_momentum)*(1+cfg.muon_momentum)
    norm = np.linalg.norm(u)
    singular = norm/(norm+cfg.eps)
    for _ in range(5):
        singular = 3.4445*singular-4.775*singular**3+2.0315*singular**5
    for _ in range(2):
        singular = 1.5*singular-.5*singular**3
    np.testing.assert_allclose(actual, u/norm*singular*np.sqrt(3), rtol=1e-13)
    assert actual.dtype == momentum.dtype == jnp.float64


def test_soap_projection_refresh_and_numpy_update():
    g = jnp.array([[1.,2.],[-.3,.7],[.8,-1.]])
    cfg = AdaptiveRecipe(method="soap", b1=.95, b2=.95, eps=1e-32, precondition_frequency=1)
    state = soap_initial(g, cfg)
    np.testing.assert_allclose(project(project(g, state["bases"]), state["bases"], True), g, atol=3e-15)
    left, right = map(np.asarray, state["bases"])
    projected = left.T @ np.asarray(g) @ right
    m, v = (1-cfg.b1)*projected, (1-cfg.b2)*projected**2
    expected = left @ (m/(np.sqrt(v)+cfg.eps)) @ right.T*np.sqrt(1-cfg.b2)/(1-cfg.b1)
    actual, updated = soap_direction(g, state, jnp.array(1), cfg)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    physical_m = left @ m @ right.T
    np.testing.assert_allclose(project(updated["m"], updated["bases"], True), physical_m, atol=1e-14)
    for q in updated["bases"]:
        np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-14)
    for leaf in jax.tree.leaves(updated):
        assert leaf.dtype == jnp.float64


def test_soap_bias_keeps_its_epsilon_convention():
    g = jnp.array([1e-12, -2e-12])
    cfg = AdaptiveRecipe(method="soap", b1=.95, b2=.95, eps=1e-8)
    actual, _ = soap_direction(g, soap_initial(g, cfg), jnp.array(1), cfg)
    expected = np.asarray(g)/(np.abs(g)+cfg.eps/np.sqrt(1-cfg.b2))
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_soap_variance_tracks_each_sorted_eigenaxis():
    _, variance = refresh_bases((jnp.diag(jnp.array([1.,4.])), jnp.diag(jnp.array([3.,1.]))),
        (jnp.eye(2), jnp.eye(2)), jnp.array([[1.,2.],[3.,4.]]))
    np.testing.assert_array_equal(variance, [[3.,4.],[1.,2.]])
    with pytest.raises(ValueError, match="FP64"):
        make_adaptive_solver(lambda p:jnp.sum(p*p), jnp.ones(4, dtype=jnp.float32), AdaptiveRecipe())


@pytest.mark.parametrize("method", ["adam", "muon", "soap"])
def test_adaptive_resume_and_failed_step_preserve_model(tmp_path, method):
    cfg = AdaptiveRecipe(method=method, eps=1e-16, precondition_frequency=2)
    initial, step = make_adaptive_solver(lambda p:jnp.sum((p-.2)**2), jnp.arange(7)/10., cfg)
    state = step(step(initial))
    save_tree(tmp_path/"state.npz", state)
    resumed = load_tree(tmp_path/"state.npz", initial)
    for a,b in zip(jax.tree.leaves(step(state)), jax.tree.leaves(step(resumed))):
        np.testing.assert_array_equal(a,b)
    # A deliberately overflowing rate must not corrupt the live or selected model.
    bad, step = make_adaptive_solver(lambda p:jnp.sum(p*p), jnp.ones(7), replace(cfg, learning_rate=1e308))
    out = step(bad)
    assert out["status"] == 1 and out["steps"] == 0
    np.testing.assert_array_equal(out["x"], bad["x"])
    np.testing.assert_array_equal(out["best_x"], bad["best_x"])
