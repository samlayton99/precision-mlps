import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import function_sweep_100k as data
from experiments.expD06_fixed_center_scales import readout_gradient_kernel as kernel


def same_tree(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(u, v)


def test_factorization_including_zero_and_signed_readouts():
    g, p, x, y = data.setup("mixed", 0, 1)
    p = {**p, "c": p["c"].at[1:5].set(jnp.array([0., 1e-30, -.1, .1])),
         "gamma": p["gamma"].at[:4].set(jnp.array([0., -4., 20., -30.]))}
    value, gradient, signal = kernel.evaluate(p, x, y, g.centers)
    np.testing.assert_allclose(gradient["gamma"], p["c"][1:]*signal, rtol=2e-13, atol=1e-18)
    assert gradient["gamma"][0] == 0 and np.isfinite(signal).all()
    direction = jnp.sin(jnp.arange(g.width))
    eps = 1e-5
    left, right = [kernel.original.loss({**p, "gamma":p["gamma"]+sign*eps*direction}, x, y, g.centers)
                   for sign in (-1, 1)]
    np.testing.assert_allclose((right-left)/(2*eps), jnp.dot(gradient["gamma"], direction), rtol=1e-6, atol=1e-10)


def test_hard_and_soft_coefficients_and_frozen_allocation():
    c = jnp.array([0., 1e-30, -.02, 10.])
    alpha = jnp.array([.1, .2, .3, .4])
    signal = jnp.array([1., 2., 3., -4.])
    gradient = dict(gamma=c*signal, c=jnp.arange(5.), centers=jnp.arange(4.))
    initial_gain = kernel.soft_gain(c, alpha)
    hard = kernel.moment_input(gradient, signal, c, alpha, initial_gain, "hard_pre")
    np.testing.assert_array_equal(hard["gamma"], [0., 2., -3., -4.])
    soft = kernel.moment_input(gradient, signal, c, alpha, initial_gain, "soft_pre")
    np.testing.assert_allclose(soft["gamma"], c/np.hypot(c, .1*alpha)*signal)
    assert soft["gamma"][0] == 0
    for k in ("c", "centers"):
        np.testing.assert_array_equal(hard[k], gradient[k])
        np.testing.assert_array_equal(soft[k], gradient[k])
    changed = {**gradient, "gamma":2*c*signal}
    fixed = kernel.moment_input(changed, signal, 2*c, alpha, initial_gain, "frozen_pre")
    np.testing.assert_array_equal(fixed["gamma"], initial_gain*changed["gamma"])


def test_ordinary_trajectory_matches_historical_kernel():
    g, p, x, y = data.setup("mixed", 1, 1)
    old = kernel.original.initial_state(p, x, y, g.centers)
    new = kernel.initial_state(p, x, y, g)
    rates = (.001*np.sqrt(g.h), .001*g.h**-1, .001*np.sqrt(g.h))
    original = jax.jit(kernel.original.make_step("adam", g, x, y))
    current = jax.jit(kernel.make_step(g, x, y, "ordinary"))
    for _ in range(6):
        old, old_trace = original(old, *rates)
        new, new_trace = current(new, *rates)
        same_tree(old, {k:new[k] for k in old})
        np.testing.assert_array_equal(old_trace, new_trace[:15])


def test_pre_and_post_use_declared_moments():
    g, p, x, y = data.setup("mixed", 0, 1)
    state = kernel.initial_state(p, x, y, g)
    rates = (.001*np.sqrt(g.h), .001*g.h**-1, .001*np.sqrt(g.h))
    results = {rule:jax.jit(kernel.make_step(g, x, y, rule))(state, *rates)[0]
               for rule in kernel.RULES}
    same_tree(results["ordinary"]["m"], results["soft_post"]["m"])
    same_tree(results["ordinary"]["v"], results["soft_post"]["v"])
    for rule in kernel.RULES:
        supplied = kernel.moment_input(state["gradient"], state["slope_signal"], p["c"][1:],
                                      g.alpha[1:], state["initial_gain"], rule)
        np.testing.assert_allclose(results[rule]["m"]["gamma"], .1*supplied["gamma"], rtol=1e-15)
        np.testing.assert_allclose(results[rule]["v"]["gamma"], .001*supplied["gamma"]**2, rtol=1e-15)
        np.testing.assert_array_equal(results[rule]["params"]["c"], results["ordinary"]["params"]["c"])
        np.testing.assert_array_equal(results[rule]["params"]["centers"], results["ordinary"]["params"]["centers"])


@pytest.mark.parametrize("rule", kernel.RULES)
def test_own_trajectory_exact_resume_and_persistent_initial_gain(rule):
    g, p, x, y = data.setup("five_sine", 0, 1)
    initial = jax.tree.map(lambda a:a[None], kernel.initial_state(p, x, y, g))
    rates = tuple(jnp.array([v]) for v in (.001*g.h, .001*g.h**-.5, .001*np.sqrt(g.h)))
    part = kernel.make_chunk(g, x, y, rule, 3)
    middle, a = part(initial, *rates)
    resumed, b = part(middle, *rates)
    whole, trace = kernel.make_chunk(g, x, y, rule, 6)(initial, *rates)
    same_tree(resumed, whole)
    np.testing.assert_array_equal(jnp.concatenate([a, b]), trace)
    np.testing.assert_array_equal(initial["initial_gain"], whole["initial_gain"])
    assert np.isfinite(trace).all() and trace.shape == (6, 1, len(kernel.TRACE))
