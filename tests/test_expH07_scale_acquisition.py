"""Numerical contracts for the scale/direction experiment."""
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import roots_hermitenorm

from experiments.expH07_scale_acquisition import data, kernel

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("kappa", data.KAPPAS)
def test_population_normalization(kappa):
    z, weights = roots_hermitenorm(256)
    values = data.profile(z, kappa)
    np.testing.assert_allclose(weights @ values / np.sqrt(2*np.pi), 0, atol=1e-14)
    np.testing.assert_allclose(weights @ values**2 / np.sqrt(2*np.pi), 1, atol=2e-13)


def test_paired_parameters_and_information_boundaries():
    reference = data.initial_params(0, 1, "learned", 16)
    for r in data.RS:
        for direction in ("oracle", "learned"):
            params = data.initial_params(0, r, direction, 16)
            for key in ("b", "c", "gamma", "centers"):
                np.testing.assert_array_equal(params[key], reference[key])
            np.testing.assert_allclose(np.linalg.norm(params["u"], axis=1), 1, atol=1e-15)
            if direction == "oracle":
                np.testing.assert_array_equal(params["u"], data.teacher(0)[:, np.arange(16) % r].T)
            else:
                np.testing.assert_array_equal(params["u"], reference["u"])
    np.testing.assert_allclose(data.teacher(0).T @ data.teacher(0), np.eye(4), atol=1e-15)
    assert not np.array_equal(data.inputs(0, "train", 10), data.inputs(0, "validation", 10))
    assert not np.array_equal(data.inputs(0, "test", 10), data.inputs(0, "validation", 10))


def small_problem(direction="learned"):
    p, x, y, _, _ = data.setup(0, 2, 1., direction, width=8, counts={"train":32, "validation":16})
    return jax.tree.map(jnp.asarray, p), jnp.asarray(x), jnp.asarray(y)


def test_analytic_gradient_and_tangent_finite_difference():
    p, x, y = small_problem()
    mse, actual = kernel.evaluate(p, x, y, True)
    value, expected = jax.value_and_grad(kernel.loss)(p, x, y)
    expected["u"] = kernel.tangent(p["u"], expected["u"])
    np.testing.assert_allclose(mse, 2*value, rtol=1e-13)
    for key in kernel.GROUPS:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-11, atol=1e-14)
    direction = kernel.tangent(p["u"], jnp.asarray(np.random.default_rng(9).normal(size=p["u"].shape)))
    def displaced(sign):
        u = p["u"] + sign*1e-5*direction
        return {**p, "u": u/jnp.linalg.norm(u, axis=1, keepdims=True)}
    fd = (kernel.loss(displaced(1), x, y) - kernel.loss(displaced(-1), x, y)) / 2e-5
    np.testing.assert_allclose(fd, jnp.sum(actual["u"]*direction), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("direction", ("learned", "oracle"))
def test_frozen_parameters_batch_and_exact_disk_resume(direction, tmp_path):
    p, x, y = small_problem(direction)
    learned = direction == "learned"
    initial = kernel.initial_state(p, x, y, learned)
    batch = jax.tree.map(lambda a: jnp.stack((a, a)), initial)
    rc, rg = jnp.array([.001, .001]), jnp.array([0., .01])
    chunk = kernel.make_chunk(x, y, learned, 7)
    first, _ = chunk(batch, rc, rg)
    uninterrupted, _ = chunk(first, rc, rg)
    path = tmp_path / "state.pkl"
    path.write_bytes(pickle.dumps(jax.device_get(first)))
    resumed, _ = chunk(jax.tree.map(jnp.asarray, pickle.loads(path.read_bytes())), rc, rg)
    for a, b in zip(jax.tree.leaves(resumed), jax.tree.leaves(uninterrupted)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(resumed["params"]["gamma"][0], p["gamma"])
    np.testing.assert_array_equal(resumed["m"]["gamma"][0], 0.)
    np.testing.assert_array_equal(resumed["v"]["gamma"][0], 0.)
    np.testing.assert_allclose(np.linalg.norm(resumed["params"]["u"], axis=2), 1, atol=1e-14)
    if not learned:
        np.testing.assert_array_equal(resumed["params"]["u"], batch["params"]["u"])
        np.testing.assert_array_equal(resumed["m"]["u"], 0.)
    single, _ = kernel.make_chunk(x, y, learned, 7)(jax.tree.map(lambda a:a[:1], batch), rc[:1], rg[:1])
    for a, b in zip(jax.tree.leaves(single), jax.tree.leaves(jax.tree.map(lambda a:a[:1], first))):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
