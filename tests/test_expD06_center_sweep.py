import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import lr_sweep as sweep


def test_campaign_and_paired_initialization():
    rows = sweep.manifest((0, 1), tuple(sweep.CENTER_POWERS))
    assert len(rows) == len({r["run_id"] for r in rows}) == 1296
    assert sum(r["seed"] != 0 or r["center_factor"] != "frozen" for r in rows) == 1134
    for width in sweep.WIDTHS:
        starts = []
        for seed in (0, 1):
            g, p, _, _ = sweep.setup(width, "sine", 1, seed)
            starts.append(p)
            for name in sweep.TARGETS:
                for factor in sweep.CENTER_POWERS:
                    _, other, _, _ = sweep.setup(width, name, 1, seed, factor)
                    for key in p:
                        np.testing.assert_array_equal(p[key], other[key])
                    np.testing.assert_array_equal(other.get("centers", g.centers), g.centers)
            for optimizer in sweep.BASE:
                for factor, power in sweep.CENTER_POWERS.items():
                    expected = 0. if power is None else sweep.BASE[optimizer]*g.h**power
                    assert sweep.center_rate(g, optimizer, factor) == expected
        assert not np.array_equal(starts[0]["c"], starts[1]["c"])
        assert not np.array_equal(starts[0]["gamma"], starts[1]["gamma"])


def test_center_gradient_analytic_and_finite_difference():
    g, p, x, y = sweep.setup(256, "mixed", 1, 1, "one")
    p = {**p, "c": p["c"].at[4].set(0.), "gamma": p["gamma"].at[7].set(-.3).at[8].set(0.)}
    gradient = jax.grad(sweep.loss)(p, x, y, g.centers)
    residual = np.asarray(sweep.prediction(p, x, g.centers)-y)
    argument = (np.asarray(x)[:, None]-p["centers"])*p["gamma"]
    expected = -np.asarray(p["c"][1:]*p["gamma"])*np.mean(
        residual[:, None]/np.cosh(argument)**2, axis=0)
    np.testing.assert_allclose(gradient["centers"], expected, rtol=2e-12, atol=1e-14)
    assert gradient["centers"][3] == gradient["centers"][8] == 0
    for j in (0, 3, 7, 8, 32, 250):
        eps = 1e-5
        plus = {**p, "centers": p["centers"].at[j].add(eps)}
        minus = {**p, "centers": p["centers"].at[j].add(-eps)}
        fd = (sweep.loss(plus, x, y, g.centers)-sweep.loss(minus, x, y, g.centers))/(2*eps)
        np.testing.assert_allclose(gradient["centers"][j], fd, rtol=2e-6, atol=2e-10)


@pytest.mark.parametrize("optimizer", ["gd", "adam"])
def test_physical_center_steps_and_frozen_equivalence(optimizer):
    g, p, x, y = sweep.setup(256, "runge", 1, 0, "one")
    start = sweep.initial_state(p, x, y, g.centers)
    state = start
    frozen = sweep.initial_state({k:v for k,v in p.items() if k != "centers"}, x, y, g.centers)
    zero_rate = start
    rates = dict(zip(("c", "gamma"), sweep.rates(g, optimizer, "alpha_inv_h2")))
    rates["centers"] = sweep.center_rate(g, optimizer, "sqrt_h")
    step = jax.jit(sweep.make_step(optimizer, g, x, y))
    reference = {k:np.asarray(v).copy() for k,v in p.items()}
    m = {k:np.zeros_like(v) for k,v in reference.items()}
    v = {k:np.zeros_like(a) for k,a in reference.items()}
    for age in range(1, 9):
        gradient = jax.grad(sweep.loss)(reference, x, y, g.centers)
        for k, rate in rates.items():
            direction = np.asarray(gradient[k])
            if optimizer == "adam":
                m[k] = .9*m[k]+.1*direction
                v[k] = .999*v[k]+.001*direction**2
                direction = (m[k]/(1-.9**age))/(np.sqrt(v[k]/(1-.999**age))+1e-8)
            reference[k] -= rate*direction
        state, trace = step(state, rates["c"], rates["gamma"], rates["centers"])
        for k in p:
            np.testing.assert_allclose(state["params"][k], reference[k], rtol=2e-11, atol=2e-12)
            if optimizer == "adam":
                np.testing.assert_allclose(state["m"][k], m[k], rtol=2e-10, atol=2e-13)
                np.testing.assert_allclose(state["v"][k], v[k], rtol=2e-10, atol=2e-13)
        frozen, _ = step(frozen, rates["c"], rates["gamma"])
        zero_rate, _ = step(zero_rate, rates["c"], rates["gamma"], 0.)
        for k in ("c", "gamma"):
            np.testing.assert_allclose(frozen["params"][k], zero_rate["params"][k], rtol=2e-11, atol=2e-12)
        np.testing.assert_array_equal(zero_rate["params"]["centers"], g.centers)
    assert trace.shape == (len(sweep.TRACE)+len(sweep.CENTER_TRACE),)
    assert np.any(np.asarray(state["params"]["centers"]) != g.centers)
    assert state["center_path_over_h"] >= np.sqrt(np.mean(((state["params"]["centers"]-g.centers)/g.h)**2))


@pytest.mark.parametrize("optimizer", ["gd", "adam"])
def test_moving_batch_resume_and_failure(optimizer):
    g, p, x, y = sweep.setup(256, "sine", 1, 1, "h")
    initial = sweep.initial_state(p, x, y, g.centers)
    batch = jax.tree.map(lambda a:jnp.stack([a, a]), initial)
    rc, rg = map(jnp.asarray, zip(*[sweep.rates(g,optimizer,name) for name in ("raw", "sqrt_h_inv_h2")]))
    rt = jnp.array([sweep.center_rate(g,optimizer,f) for f in ("h", "one")])
    chunk = sweep.make_chunk(optimizer,g,x,y,3)
    first, a = chunk(batch,rc,rg,rt)
    resumed, b = chunk(first,rc,rg,rt)
    whole, trace = sweep.make_chunk(optimizer,g,x,y,6)(batch,rc,rg,rt)
    for left,right in zip(jax.tree.leaves(resumed),jax.tree.leaves(whole)):
        np.testing.assert_allclose(left,right,rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(np.concatenate([a,b]),trace,rtol=2e-12,atol=2e-13)
    step = jax.jit(sweep.make_step(optimizer,g,x,y))
    for i in range(2):
        single = initial
        for _ in range(6):
            single,_ = step(single,rc[i],rg[i],rt[i])
        for left,right in zip(jax.tree.leaves(single),jax.tree.leaves(whole)):
            np.testing.assert_allclose(left,right[i],rtol=2e-11,atol=2e-12)
    failed,values = step(initial,rc[0],rg[0],jnp.inf)
    assert failed["failed_at"] == 1 and np.isnan(values).all()
    failed,_ = step(failed,rc[0],rg[0],rt[0])
    assert failed["failed_at"] == 1
    np.testing.assert_array_equal(failed["params"]["centers"],g.centers)


def test_persisted_center_resume_and_monitors(tmp_path):
    import json
    import pickle
    from experiments.expD06_fixed_center_scales import lr_sweep_run as run
    kwargs = dict(samples_per_cell=1, seed=1, center_factor="one")
    run.run_group(256,"sine","adam",tmp_path/"resumed",200,**kwargs)
    run.run_group(256,"sine","adam",tmp_path/"resumed",400,**kwargs)
    run.run_group(256,"sine","adam",tmp_path/"whole",400,**kwargs)
    folder = run.group_name(256,"sine","adam",1,"one")
    with (tmp_path/"resumed"/folder/"latest.pkl").open("rb") as stream:
        a = pickle.load(stream)
    with (tmp_path/"whole"/folder/"latest.pkl").open("rb") as stream:
        b = pickle.load(stream)
    for left,right in zip(jax.tree.leaves(a["state"]),jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left,right)
    with np.load(tmp_path/"resumed"/folder/"trace.npz") as trace:
        np.testing.assert_array_equal(trace["values"],np.concatenate(a["histories"]))
        assert tuple(trace["columns"]) == sweep.TRACE+sweep.CENTER_TRACE
    records = json.loads((tmp_path/"resumed"/folder/"monitors.json").read_text())
    assert records[0]["center_net_over_h_rms"] == 0
    assert records[-1]["center_net_over_h_rms"] > 0
    assert records[-1]["center_path_over_h"] >= records[-1]["center_net_over_h_rms"]
    assert records[-1]["center_spacing_over_h_q0"] >= 0


def test_refit_uses_learned_centers_without_modifying_them():
    from experiments.expD06_fixed_center_scales import core
    from experiments.expD06_fixed_center_scales.lr_sweep_analysis import reference_refit
    g = core.geometry(64)
    centers = g.centers.copy()
    centers[np.argmin(np.abs(centers))] = .013
    before = centers.copy()
    gamma = np.full(g.width,40.)
    x = np.linspace(-1,1,513)
    xe = -1+2*(np.arange(1000)+.5)/1000
    y,ye = np.tanh(40*(x-.013)),np.tanh(40*(xe-.013))
    actual = reference_refit(g,gamma,x,y,xe,ye,centers=centers)
    stale = reference_refit(g,gamma,x,y,xe,ye)
    assert actual["midpoint_mse"] < 1e-20
    assert stale["midpoint_mse"] > 1e-12
    np.testing.assert_array_equal(before,centers)


def test_two_seed_comparisons_keep_failures_and_pair_exactly():
    from experiments.expD06_fixed_center_scales.center_sweep_analysis import comparisons
    rows = []
    for factor,scores in [("frozen",[2.,8.]),("h",[1.,16.])]:
        for seed,score in enumerate(scores):
            rows.append(dict(width=256,target="sine",optimizer="gd",prescription="raw",
                center_factor=factor,seed=seed,run_id=f"{factor}_{seed}",status="complete",tail_mse=score,
                center_net_over_h_rms=1.,center_max_displacement_over_h=2.))
    aggregates,paired,_ = comparisons(rows)
    assert [r["mean_tail_mse"] for r in aggregates] == [5.,8.5]
    assert [r["tail_ratio_to_frozen"] for r in paired] == [.5,2.]
    rows[-1].update(status="nonfinite",tail_mse=None)
    aggregates,paired,_ = comparisons(rows)
    assert aggregates[-1]["mean_tail_mse"] is None and aggregates[-1]["failed_seeds"] == 1
    assert paired[-1]["tail_ratio_to_frozen"] is None
    with pytest.raises(ValueError,match="Duplicate"):
        comparisons(rows+rows[:1])


def test_initial_refit_cache_distinguishes_seeds():
    from experiments.expD06_fixed_center_scales.lr_sweep_analysis import initial_decomposition
    zero = initial_decomposition(256,0)
    one = initial_decomposition(256,1)
    assert zero is initial_decomposition(256,0)
    assert one is initial_decomposition(256,1)
    assert not np.allclose(zero[1],one[1])
