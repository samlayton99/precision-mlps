import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import core
from experiments.expD06_fixed_center_scales import lr_sweep as sweep


def test_manifest_and_matched_rates():
    rows = sweep.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 162
    for width in sweep.WIDTHS:
        g = core.geometry(sweep.WIDTHS[width])
        for optimizer in sweep.BASE:
            for uniform, reference, power in [(1, 5, .5), (2, 6, 1), (3, 7, .5), (4, 8, 1)]:
                a, ga = sweep.rates(g, optimizer, sweep.PRESCRIPTIONS[uniform][0])
                b, gb = sweep.rates(g, optimizer, sweep.PRESCRIPTIONS[reference][0])
                np.testing.assert_array_equal(a[1:][g.core], b[1:][g.core])
                assert a[0] == b[0] and ga == gb
                np.testing.assert_allclose(b[1:]/a[1:], (g.alpha[1:]/g.ordinary_alpha)**power)


def test_initialization_and_target_normalization():
    for width in sweep.WIDTHS:
        g, params, _, _ = sweep.setup(width, "sine", 1)
        z, xi = np.random.default_rng(0).standard_normal((2, width))
        s = math.sqrt(2/(width+1))
        np.testing.assert_allclose(params["c"][1:], np.sqrt(g.alpha[1:])*s*xi*np.sign(z))
        np.testing.assert_allclose(params["gamma"], (5/3)*s*np.abs(z))
        assert params["c"][0] == 0
        for name in sweep.TARGETS:
            paired = sweep.setup(width, name, 1)[1]
            for k in params:
                np.testing.assert_array_equal(params[k], paired[k])
    x, w = np.polynomial.legendre.leggauss(512)
    for name in sweep.TARGETS:
        np.testing.assert_allclose(np.dot(w, sweep.target(x, name, np)**2)/2, 1., rtol=1e-12)


def test_physical_gradient_finite_difference_including_zero_readout():
    g, p, x, y = sweep.setup(256, "mixed", 1)
    p = {"c": p["c"].at[4].set(0.), "gamma": p["gamma"].at[7].set(-.3)}
    grad = jax.grad(sweep.loss)(p, x, y, g.centers)
    assert grad["gamma"][3] == 0
    for key, slots in [("c", [0, 1, 16, 250]), ("gamma", [0, 7, 16, 250])]:
        for j in slots:
            eps = 1e-5
            plus = {**p, key: p[key].at[j].add(eps)}
            minus = {**p, key: p[key].at[j].add(-eps)}
            fd = (sweep.loss(plus, x, y, g.centers)-sweep.loss(minus, x, y, g.centers))/(2*eps)
            np.testing.assert_allclose(grad[key][j], fd, rtol=2e-6, atol=2e-10)


@pytest.mark.parametrize("optimizer", ["gd", "adam"])
def test_physical_steps_against_independent_recurrence(optimizer):
    g, p, x, y = sweep.setup(256, "runge", 1)
    state = sweep.initial_state(p, x, y, g.centers)
    rc, rg = sweep.rates(g, optimizer, "alpha_inv_h2")
    update = jax.jit(sweep.make_step(optimizer, g, x, y))
    reference = {k: np.asarray(v).copy() for k, v in p.items()}
    m = {k: np.zeros_like(v) for k, v in reference.items()}
    v = {k: np.zeros_like(a) for k, a in reference.items()}
    centers = g.centers.copy()
    for age in range(1, 9):
        grad = jax.grad(sweep.loss)(reference, x, y, g.centers)
        for k, rate in [("c", rc), ("gamma", rg)]:
            a = np.asarray(grad[k])
            if optimizer == "adam":
                m[k] = .9*m[k]+.1*a
                v[k] = .999*v[k]+.001*a*a
                a = (m[k]/(1-.9**age))/(np.sqrt(v[k]/(1-.999**age))+1e-8)
            reference[k] -= rate*a
        state, trace = update(state, rc, rg)
        for k in p:
            np.testing.assert_allclose(state["params"][k], reference[k], rtol=2e-11, atol=2e-12)
            if optimizer == "adam":
                np.testing.assert_allclose(state["m"][k], m[k], rtol=2e-10, atol=2e-13)
                np.testing.assert_allclose(state["v"][k], v[k], rtol=2e-10, atol=2e-13)
        np.testing.assert_allclose(trace[0], 2*sweep.loss(state["params"], x, y, centers), rtol=2e-12)
    np.testing.assert_array_equal(centers, g.centers)


@pytest.mark.parametrize("optimizer", ["gd", "adam"])
def test_batch_independence_and_chunk_resume(optimizer):
    g, p, x, y = sweep.setup(256, "sine", 1)
    initial = sweep.initial_state(p, x, y, g.centers)
    batch = jax.tree.map(lambda a: jnp.stack([a, a]), initial)
    pairs = [sweep.rates(g, optimizer, name) for name in ["raw", "sqrt_h_inv_h"]]
    rc, rg = map(jnp.asarray, zip(*pairs))
    chunk = sweep.make_chunk(optimizer, g, x, y, 3)
    first, a = chunk(batch, rc, rg)
    resumed, b = chunk(first, rc, rg)
    full, trace = sweep.make_chunk(optimizer, g, x, y, 6)(batch, rc, rg)
    for left, right in zip(jax.tree.leaves(resumed), jax.tree.leaves(full)):
        np.testing.assert_allclose(left, right, rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(np.concatenate([a,b]), trace, rtol=2e-12, atol=2e-13)
    step = jax.jit(sweep.make_step(optimizer, g, x, y))
    for i in range(2):
        single = initial
        for _ in range(6):
            single, _ = step(single, rc[i], rg[i])
        for left, right in zip(jax.tree.leaves(single), jax.tree.leaves(full)):
            np.testing.assert_allclose(left, right[i], rtol=2e-11, atol=2e-12)


def test_failure_is_retained_and_tail_requires_full_post_update_window():
    g, p, x, y = sweep.setup(256, "sine", 1)
    initial = sweep.initial_state(p, x, y, g.centers)
    step = jax.jit(sweep.make_step("gd", g, x, y))
    failed, trace = step(initial, jnp.full(g.width+1, jnp.inf), 1.)
    assert failed["failed_at"] == 1 and np.isnan(trace).all()
    again, _ = step(failed, jnp.ones(g.width+1), 1.)
    assert again["failed_at"] == 1
    np.testing.assert_array_equal(again["params"]["c"], initial["params"]["c"])
    mse = np.zeros(sweep.STEPS)
    mse[-sweep.TAIL] = sweep.TAIL
    assert sweep.tail_score(mse) == 1
    with pytest.raises(ValueError):
        sweep.tail_score(mse[:-1])
    mse[0] = np.nan
    assert sweep.tail_score(mse) is None


def test_persisted_resume_and_source_guard(tmp_path):
    import json
    import pickle
    from experiments.expD06_fixed_center_scales import lr_sweep_run as run
    run.run_group(256, "sine", "adam", tmp_path/"resumed", 200, samples_per_cell=1)
    run.run_group(256, "sine", "adam", tmp_path/"resumed", 400, samples_per_cell=1)
    repeated = run.run_group(256, "sine", "adam", tmp_path/"resumed", 400, samples_per_cell=1)
    assert "median_seconds_per_200" in repeated and repeated["step"] == 400
    run.run_group(256, "sine", "adam", tmp_path/"whole", 400, samples_per_cell=1)
    folder = "W256_sine_adam"
    with (tmp_path/"resumed"/folder/"latest.pkl").open("rb") as stream:
        a = pickle.load(stream)
    with (tmp_path/"whole"/folder/"latest.pkl").open("rb") as stream:
        b = pickle.load(stream)
    for left, right in zip(jax.tree.leaves(a["state"]), jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(np.concatenate(a["histories"]), np.concatenate(b["histories"]))
    with np.load(tmp_path/"resumed"/folder/"trace.npz") as trace:
        np.testing.assert_array_equal(trace["values"], np.concatenate(a["histories"]))
    config = tmp_path/"resumed"/folder/"configuration.json"
    value = json.loads(config.read_text())
    value["source_sha256"] = "different"
    config.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="different configuration"):
        run.run_group(256, "sine", "adam", tmp_path/"resumed", 600, samples_per_cell=1)


def test_detached_reference_refit_uses_common_metric():
    from experiments.expD06_fixed_center_scales.lr_sweep_analysis import reference_refit
    g = core.geometry(64)
    gamma = np.full(g.width, .25/g.h)
    before = gamma.copy()
    x = np.linspace(-1,1,513)
    xe = -1+2*(np.arange(1000)+.5)/1000
    y, ye = sweep.target(x,"sine",np), sweep.target(xe,"sine",np)
    result = reference_refit(g,gamma,x,y,xe,ye)
    assert result["train_mse"] < 1e-8
    assert result["midpoint_mse"] < 1e-8
    assert 0 < result["rank"] <= g.width+1
    np.testing.assert_array_equal(before,gamma)
