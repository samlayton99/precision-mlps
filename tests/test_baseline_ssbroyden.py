import os
from dataclasses import replace

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.optimizers import Recipe, custom_update, make_solver, retain_best

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["custom", "custom:zoom", "custom:approx-wolfe", "library"])
def recipe(request):
    if request.param == "library" and not os.environ.get("SSBROYDEN_SOURCE"):
        pytest.skip("Set SSBROYDEN_SOURCE to the pinned source directory")
    impl, _, search = request.param.partition(":")
    return Recipe(implementation=impl, line_search=search or "legacy")


def build(loss, x, recipe):
    return make_solver(loss, jnp.asarray(x, dtype=jnp.float64), recipe, os.environ.get("SSBROYDEN_SOURCE"))


def test_nonunit_step_has_consistent_endpoint(recipe):
    loss = lambda x: .5 * jnp.sum(jnp.array([1., 10.]) * x*x)
    st, step = build(loss, [1., 2.], recipe)
    out = step(st)
    assert int(out["status"]) == 0
    assert float(out["alpha"]) != 1
    np.testing.assert_allclose(out["f"], loss(out["x"]), rtol=1e-14)
    np.testing.assert_allclose(out["g"], jax.grad(loss)(out["x"]), rtol=1e-14)
    H = out["opt"]["H"] if recipe.implementation == "custom" else out["opt"].f_info.hessian_inv.pytree
    np.testing.assert_allclose(H @ (out["g"] - st["g"]), out["x"] - st["x"], rtol=2e-12, atol=1e-14)
    assert np.linalg.eigvalsh(H).min() > 0


def test_exhaustion_retains_valid_state_and_best_trial(recipe):
    loss = lambda x: .5 * jnp.sum(jnp.array([1., 10.]) * x*x)
    st, step = build(loss, [1., 2.], replace(recipe, max_search=1))
    out = step(st)
    assert int(out["status"]) != 0
    np.testing.assert_array_equal(out["x"], st["x"])
    np.testing.assert_allclose(out["best_f"], loss(out["best_x"]), rtol=1e-14)
    assert out["best_f"] <= st["best_f"]


def test_best_model_survives_nonmonotonicity_and_nonfinite_trials():
    st = dict(best_x=jnp.array([1.]), best_f=jnp.array(1.), best_kind=jnp.array(0))
    st = retain_best(st, jnp.array([.1]), jnp.array(.01), 2)
    st = retain_best(st, jnp.array([.5]), jnp.array(.25), 1)
    st = retain_best(st, jnp.array([jnp.nan]), jnp.array(jnp.nan), 2)
    assert float(st["best_f"]) == .01 and int(st["best_kind"]) == 2


def test_tiny_positive_curvature_updates_but_negative_does_not():
    H = jnp.eye(2)
    s = jnp.array([1e-10, 2e-10]); y = s * jnp.array([2., 3.]); g = -s
    low, _, guard = custom_update(H, s, y, g, 1., .5, Recipe())
    high, _, _ = custom_update(H, s, y, g, 1., .5, Recipe(curvature=np.finfo(float).eps))
    assert not guard
    assert np.linalg.norm(low - H) > .1
    np.testing.assert_array_equal(high, H)
    negative, _, guard = custom_update(H, s, -y, g, 1., .5, Recipe())
    assert guard
    np.testing.assert_array_equal(negative, H)


@pytest.mark.parametrize("search", ["zoom", "approx-wolfe"])
def test_zoom_expands_to_large_steps_and_checks_wolfe(search):
    cfg = Recipe(line_search=search)
    loss = lambda x: 1e-6*jnp.sum((x-1)**2)
    st, step = build(loss, [3., 4.], cfg)
    out = step(st)
    assert int(out["status"]) == 0 and out["alpha"] > 1000
    direction = -st["g"]
    slope = st["g"] @ direction
    assert abs(out["g"] @ direction) <= cfg.c2*abs(slope)
    assert out["f"] <= st["f"]+cfg.c1*out["alpha"]*slope
    np.testing.assert_allclose(out["x"], st["x"]+out["alpha"]*direction, rtol=0, atol=0)


@pytest.mark.parametrize("search", ["zoom", "approx-wolfe"])
def test_zoom_does_not_accept_an_unrepresentable_displacement(search):
    st, step = build(lambda x: 1e-40*jnp.sum(x*x), [1., 2.], Recipe(line_search=search))
    out = step(st)
    assert int(out["status"]) == 3 and int(out["steps"]) == 0
    np.testing.assert_array_equal(out["x"], st["x"])
    np.testing.assert_array_equal(out["opt"]["H"], st["opt"]["H"])


def test_update_against_80_digit_calculation():
    with mp.workdps(80):
        H = mp.matrix([[2, .1], [.1, 1]])
        g = mp.matrix([1, 2]); alpha = mp.mpf('.25')
        s = -alpha * H*g; y = mp.matrix([[3, .2], [.2, 2]]) * s
        sy = (s.T*y)[0]; Hy = H*y; yHy = (y.T*Hy)[0]
        h = yHy/sy; b = -alpha*(s.T*g)[0]/sy; a = b*h-1
        rho = min(1, h*(1-mp.sqrt(abs(a/(1+a)))))
        theta = max((rho-1)/a, min(1/rho, (1-b)/b))
        cap = min(1, 1/b); sigma = 1+theta*a; power = abs(sigma)**-1
        tau = min(cap*power, sigma) if theta <= 0 else cap*min(power, 1/theta)
        v = s/sy-Hy/yHy; phi = (1-theta)/(1+a*theta)
        expected = (H-Hy*Hy.T/yHy+phi*yHy*v*v.T)/tau+s*s.T/sy
        arr = lambda m: jnp.array(np.array(m.tolist(), dtype=float).squeeze())
        actual, _, guard = custom_update(arr(H), arr(s), arr(y), arr(g), float(alpha), .5, Recipe())
        assert not guard
        np.testing.assert_allclose(actual, arr(expected), rtol=3e-14, atol=1e-15)


@pytest.mark.parametrize("problem", ["rosenbrock", "scaled", "mlp"])
def test_small_problem_decreases_and_keeps_true_gradients(recipe, problem):
    if problem == "rosenbrock":
        loss = lambda x: (1-x[0])**2+100*(x[1]-x[0]**2)**2
        x = [-1.2, 1.]
    elif problem == "scaled":
        loss = lambda x: (x[0]-1)**2+1e-8*(x[1]+2)**2
        x = [3., 4.]
    else:
        grid = jnp.linspace(-1., 1., 32)
        loss = lambda p: jnp.mean((p[0]*jnp.tanh(p[1]*grid+p[2])+p[3]-jnp.sin(grid))**2)
        x = [.8, .9, .1, -.1]
    st, step = build(loss, x, recipe)
    first = float(st["f"])
    for _ in range(30):
        st = step(st)
        if int(st["status"]):
            break
    assert float(st["best_f"]) < first
    # Fused residual arithmetic differs from eager evaluation near a zero;
    # its absolute loss error scales with residual magnitude, not loss itself.
    loss_bound = 64 * np.finfo(float).eps * np.sqrt(float(st["f"])) * (1 + np.linalg.norm(st["x"])**4)
    np.testing.assert_allclose(st["f"], loss(st["x"]), rtol=1e-10, atol=loss_bound)
    np.testing.assert_allclose(st["g"], jax.grad(loss)(st["x"]), rtol=1e-10, atol=1e-14)
