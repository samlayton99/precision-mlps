"""Checks that distinguish the proposed physical experiment from coordinate GD."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import core
from experiments.expD06_fixed_center_scales import physical_study as study


def toy():
    params = {"c": jnp.array([.03, -.02, 0., .5]),
              "gamma": jnp.array([-.4, .2, 1.3])}
    x = jnp.linspace(-1, 1, 41)
    return params, x, core.target(x, "sine"), jnp.array([-.7, .0, .8])


def test_physical_gradient_and_zero_readout():
    p, x, y, centers = toy()
    grad = study.gradient_input(p, x, y, centers)
    ref = jax.grad(study.loss)(p, x, y, centers)
    for key in p:
        np.testing.assert_allclose(grad[key], ref[key], rtol=2e-12, atol=2e-14)
        for j in range(p[key].size):
            epsilon = 1e-5
            plus = dict(p, **{key: p[key].at[j].add(epsilon)})
            minus = dict(p, **{key: p[key].at[j].add(-epsilon)})
            fd = (study.loss(plus, x, y, centers)-study.loss(minus, x, y, centers))/(2*epsilon)
            np.testing.assert_allclose(grad[key][j], fd, rtol=2e-7, atol=2e-10)
    signed = study.gradient_input(p, x, y, centers, "direct_sign")
    np.testing.assert_array_equal(signed["c"], grad["c"])
    assert grad["gamma"][1] == signed["gamma"][1] == 0
    np.testing.assert_allclose(np.asarray(signed["gamma"])[[0, 2]],
        np.asarray(grad["gamma"])[[0, 2]]/np.abs(np.asarray(p["c"])[[1, 3]]), rtol=2e-14)


@pytest.mark.parametrize("optimizer", ["gd", "adam"])
@pytest.mark.parametrize("policy", ["ordinary", "direct_sign"])
def test_physical_step_resume_and_centers(optimizer, policy):
    p, x, y, centers = toy()
    original_centers = np.asarray(centers).copy()
    tx = study.transformation(optimizer)
    step = study.make_step(optimizer, policy)
    state = tx.init(p)
    gradient = study.gradient_input(p, x, y, centers, policy)
    new, next_state = step(p, state, x, y, centers, .002, .3)
    for key, rate in (("c", .002), ("gamma", .3)):
        v = gradient[key]
        direction = v if optimizer == "gd" else v/(jnp.abs(v)+study.EPSILON)
        np.testing.assert_allclose(new[key], p[key]-rate*direction, rtol=2e-12, atol=2e-14)
    if optimizer == "adam":
        for key in p:
            np.testing.assert_allclose(next_state[0].mu[key], .1*gradient[key], atol=1e-15)
            np.testing.assert_allclose(next_state[0].nu[key], .001*gradient[key]**2, atol=1e-15)
    restored = jax.tree.map(lambda a: jnp.asarray(np.array(a)), (new, next_state))
    expected = step(new, next_state, x, y, centers, .002, .3)
    resumed = step(*restored, x, y, centers, .002, .3)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(resumed)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(centers, original_centers)
    assert p["gamma"][0] < 0  # Signed slopes are not clipped/canonicalized during updates.


def test_initialization_and_matrix_are_paired_and_from_scratch():
    rows = study.run_matrix()
    assert len(rows) == 136
    assert len({r["run_id"] for r in rows}) == len(rows)
    for optimizer in study.GRIDS:
        candidates = {}
        for policy in ("ordinary", "direct_sign"):
            candidates[policy] = {(r["rate_c"], r["rate_gamma"]) for r in rows
                if r["optimizer"] == optimizer and r["policy"] == policy}
        assert candidates["ordinary"] == candidates["direct_sign"]
    for row in rows:
        assert row["start_update"] == 0 and row["end_update"] == 320000
        assert row["rate_bias"] == row["rate_c"]
        assert row["eligible_separate"]
    for seed in (0, 1):
        g, p, _, _ = study.setup(seed)
        same = study.setup(seed)[1]
        assert g.width == 512 and g.n == 467 and g.radius == 22
        assert study.digest(p) == study.digest(same)
        np.testing.assert_array_equal(np.abs(p["c"][1:]), g.alpha[1:])
        assert p["c"][0] == 0


def test_complete_tail_metric_and_failures():
    mse = np.full((2, study.HORIZON), 100.)
    mse[0, -study.WINDOW:] = .2
    mse[1, -study.WINDOW:] = .4
    assert study.tail_score(mse) == pytest.approx(.3)
    mse[0, 100] = np.nan
    assert np.isinf(study.tail_score(mse))
    with pytest.raises(ValueError, match="Incomplete"):
        study.tail_score(mse[:, :-1])
