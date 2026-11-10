import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.addons import (
    build_training, coordinate_functions, make_setup, repair_metric, transformed_loss)
from experiments.adam_ssbroyden_baselines.optimizers import Recipe
from experiments.adam_ssbroyden_baselines.run import problem, validation_problem

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("coordinates", ["physical", "neighbor", "neighbor-normalized"])
def test_coordinates_preserve_start_and_full_trainable_function(coordinates):
    p, loss, grid, _ = problem("sine", 4, 1, 64)
    p = p.at[4:8].set(jnp.array([.1, -.2, .3, -.4]))
    setup = make_setup(p, grid, loss, coordinates)
    native, decode = coordinate_functions(setup, coordinates)
    np.testing.assert_array_equal(decode(native), p)
    jac = jax.jacfwd(decode)(native)
    assert np.linalg.matrix_rank(jac) == p.size
    direction = jnp.asarray(np.random.default_rng(2).normal(size=p.size))
    native_loss = lambda z: loss(decode(z))
    actual = jax.grad(native_loss)(native) @ direction
    h = 1e-6/jnp.linalg.norm(jac @ direction)
    fd = (native_loss(native+h*direction)-native_loss(native-h*direction))/(2*h)
    np.testing.assert_allclose(actual, fd, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("method", ["identity", "gradient-scaled", "diagonal", "eigen"])
def test_metric_repair_recovers_descent_from_indefinite_matrix(method):
    H = jnp.array([[-3., .4], [.4, 2.]])
    gradient = jnp.array([1., .1])
    assert gradient @ (-H @ gradient) > 0
    fixed = jax.jit(lambda h, g: repair_metric(h, g, method))(H, gradient)
    np.testing.assert_allclose(fixed, fixed.T, atol=0, rtol=0)
    assert np.linalg.eigvalsh(fixed).min() > 0
    assert gradient @ (-fixed @ gradient) < 0


def test_zero_features_have_a_finite_invertible_neighbor_map():
    p, loss, grid, _ = problem("sine", 4, 1, 16)
    p = p.at[:8].set(0.)
    setup = make_setup(p, grid, loss, "neighbor-normalized")
    native, decode = coordinate_functions(setup, "neighbor-normalized")
    np.testing.assert_array_equal(decode(native), p)
    assert np.linalg.matrix_rank(jax.jacfwd(decode)(native)) == p.size


@pytest.mark.parametrize("objective", ["mse", "normalized", "sqrt", "log"])
def test_transformed_training_keeps_raw_metrics_and_gradients(objective):
    p, loss, grid, _ = problem("sine", 4, 1, 64)
    val, _, _ = validation_problem("sine", 128)
    st, step, raw, _, decode, setup = build_training(p, grid, loss, val,
        Recipe(line_search="approx-wolfe"), objective, "neighbor", "identity")
    objective_loss, _ = transformed_loss(raw, setup["reference_mse"], objective)
    for _ in range(6):
        st = step(st)
        if st["status"] != 0:
            break
    assert st["steps"] > 0
    np.testing.assert_allclose(st["f"], loss(decode(st["x"])), rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(st["g"], jax.grad(objective_loss)(st["x"]), rtol=1e-11, atol=1e-13)
    assert st["f"] >= 0 and st["best_f"] <= setup["reference_mse"]


def test_recovery_stops_after_three_zero_progress_resets():
    p = jnp.array([1., 2., 3., 4.])
    loss = lambda p: 1e-40*jnp.sum(p*p)
    st, step, *_ = build_training(p, jnp.linspace(-1., 1., 8), loss, loss,
                                  Recipe(line_search="zoom"), recovery="identity")
    for _ in range(5):
        st = step(st)
        if st["status"] != 0:
            break
    assert st["status"] == 3
    assert st["resets"] == 3 and st["zero_progress_resets"] == 3 and st["steps"] == 0
    np.testing.assert_array_equal(st["x"], p)


@pytest.mark.parametrize("objective", ["normalized", "sqrt", "log"])
def test_zero_loss_is_terminal_without_epsilon_or_nonfinite_gradient(objective):
    p = jnp.zeros(4)
    loss = lambda p: jnp.sum(p*p)
    st, *_ = build_training(p, jnp.linspace(-1., 1., 8), loss, loss, Recipe(), objective)
    assert st["status"] == 5 and st["best_f"] == 0
    assert jnp.all(jnp.isfinite(st["g"]))
