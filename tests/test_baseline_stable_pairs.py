import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.run import predict
from experiments.adam_ssbroyden_baselines.stable_pairs import (
    make_pairing, paired_predict, sech_squared, stable_tanh, tanh_difference)

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("center", [0., .7, -1.2, 20., -20.])
def test_coincident_neuron_difference_has_correct_first_and_second_derivatives(center):
    f = lambda d: tanh_difference(center+d, jnp.asarray(center), d)
    s = float(sech_squared(jnp.asarray(center)))
    assert jax.jit(f)(0.) == 0
    np.testing.assert_allclose(jax.jit(jax.grad(f))(0.), s, rtol=2e-14)
    np.testing.assert_allclose(jax.jit(jax.grad(jax.grad(f)))(0.),
                               -2*np.tanh(center)*s, rtol=3e-14, atol=1e-30)


def test_saturated_nearby_neurons_preserve_difference_and_gradient_in_fp64():
    delta = 2.**-46
    assert jnp.tanh(20.+delta)-jnp.tanh(20.) == 0
    actual = jax.jit(tanh_difference)(20.+delta, 20., delta)
    expected = 4*np.exp(-40)*delta
    np.testing.assert_allclose(actual, expected, rtol=8e-14)
    assert actual.dtype == jnp.float64 and actual > 0
    np.testing.assert_allclose(jax.grad(stable_tanh)(20.), 4*np.exp(-40), rtol=2e-15)
    np.testing.assert_allclose(tanh_difference(-1000., 1000., -2000.), -2., rtol=1e-12)
    assert np.isfinite(jax.grad(lambda x: tanh_difference(x, -x, 2*x))(1000.))


def test_pairing_preserves_model_and_physical_derivatives_without_reparameterizing():
    rng = np.random.default_rng(42)
    p = jnp.asarray(rng.normal(size=19))
    x = jnp.linspace(-1., 1., 41)
    pairing = make_pairing(p, x)
    assert np.array_equal(np.sort(np.r_[pairing["pairs"].ravel(), pairing["single"]]), np.arange(6))
    stable = lambda p: paired_predict(p, x, pairing)
    np.testing.assert_allclose(jax.jit(stable)(p), predict(p, x), rtol=3e-14, atol=3e-15)
    np.testing.assert_allclose(jax.jacfwd(stable)(p), jax.jacfwd(lambda p: predict(p, x))(p),
                               rtol=2e-13, atol=2e-14)
    loss = lambda p: jnp.mean((stable(p)-jnp.sin(x))**2)
    reference = lambda p: jnp.mean((predict(p, x)-jnp.sin(x))**2)
    np.testing.assert_allclose(jax.hessian(loss)(p), jax.hessian(reference)(p), rtol=1e-12, atol=1e-13)


def test_opposite_identical_neurons_cancel_and_unmatched_models_work():
    p = jnp.array([.5, -.5, .2, -.2, 1e8, 1e8, .3])
    x = jnp.linspace(-1., 1., 9)
    pairing = make_pairing(p, x)
    np.testing.assert_array_equal(jax.jit(lambda p: paired_predict(p, x, pairing))(p), jnp.full(9, .3))
    single = jnp.array([1., 2., 0., .2, 1., 1., 0.])
    pairing = make_pairing(single, x)
    assert pairing["pairs"].shape == (0, 2)
    np.testing.assert_allclose(paired_predict(single, x, pairing), predict(single, x), atol=1e-15)
