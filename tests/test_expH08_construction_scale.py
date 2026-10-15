"""Construction scales, information boundaries, and the exact 1-D reduction."""
import pickle
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.expD06_fixed_center_scales import core, lr_sweep as old
from experiments.expH08_construction_scale_acquisition import data, kernel, study


def row(stage="main", setting="sqrt_h_inv_h", direction="learned", **fields):
    return next(r for r in study.manifest(stage) if r["setting"] == setting and
                r["direction"] == direction and all(r[k] == v for k,v in fields.items()))


def test_matrix_and_resolution():
    rows = study.manifest()
    assert Counter(r["stage"] for r in rows) == dict(reproduction=8,main=144,width=24,local=24)
    assert len({r["run_id"] for r in rows}) == 200
    assert len(study.benchmark_rows()) == 6
    assert all(len(g) <= 4 for g in study.groups(rows))
    for stage,n in (("main",105),("width",225),("reproduction",467)):
        r = next(r for r in rows if r["stage"] == stage)
        p,g = data.initial(r)
        rates = data.rates({**r,"setting":"sqrt_h_inv_h"},g)
        assert len(p["c"]) == r["width"] and int(g["core_intervals"]) == n
        np.testing.assert_array_equal(g["h_ref"],2/n)
        np.testing.assert_allclose(rates["c"],.001*np.sqrt(2/n))
        np.testing.assert_allclose(rates["gamma"],.001/(2/n))
        np.testing.assert_allclose(rates["centers"],.001*np.sqrt(2/n))
        assert np.min(g["alpha"]) > 0


def test_local_references_pairing_and_units():
    a = row("local")
    p,g = data.initial(a)
    other,gg = data.initial({**a,"h_policy":"local","setting":"h_inv_h"})
    for key in p:
        np.testing.assert_array_equal(p[key],other[key])
    assert g["h_ref"].max()/g["h_ref"].min() > 2.5
    for i in range(4):
        take = g["bundle_id"] == i
        np.testing.assert_array_equal(g["h_ref"][take],data.local_gaps(p["centers"][take]))
    uniform,gu = data.initial(row())
    ra = data.rates(row(),gu)
    rb = data.rates({**row(),"h_policy":"local"},gu)
    for key in ra:
        np.testing.assert_array_equal(ra[key],rb[key])
    x,y = data.samples(a,"train",30)
    raw = {**p,"gamma":p["gamma"]/4,"centers":p["centers"]*4}
    np.testing.assert_allclose(kernel.prediction(p,x),kernel.prediction(raw,x*4),atol=1e-14)
    for split in ("validation","test"):
        assert not np.array_equal(x,data.samples(a,split,30)[0])
    for r in (1,2,4):
        other,_ = data.initial({**a,"r":r,"kappa":2.})
        for key in p:
            np.testing.assert_array_equal(other[key],p[key])
    oracle,_ = data.initial({**a,"direction":"oracle"})
    for key in ("c","gamma","centers","b"):
        np.testing.assert_array_equal(oracle[key],p[key])


@pytest.mark.parametrize("setting",study.CONSTRUCTION)
def test_embedded_original_updates(setting):
    r = row("reproduction",setting,"oracle")
    p,g,x,y,_,_ = data.setup(r,{"train":129,"validation":16})
    original_geometry = core.geometry(467)
    c,gamma = core.initial_physical(original_geometry,0,"xavier_a_reference")
    np.testing.assert_array_equal(np.r_[p["b"],p["c"]],c)
    np.testing.assert_array_equal(p["gamma"],gamma)
    original_params = dict(c=jnp.asarray(c),gamma=jnp.asarray(gamma),centers=jnp.asarray(p["centers"]))
    x,y = jnp.asarray(x),jnp.asarray(y)
    current = kernel.initial_state(p,x,y,False)
    reference = old.initial_state(original_params,x[:,0],y,original_geometry.centers)
    rates = jax.tree.map(jnp.asarray,data.rates(r,g))
    expected_c,expected_gamma = old.rates(original_geometry,"adam",setting)
    np.testing.assert_allclose(np.r_[rates["b"],rates["c"]],expected_c,rtol=1e-15)
    np.testing.assert_allclose(rates["gamma"],expected_gamma,rtol=1e-15)
    update = jax.jit(kernel.make_step(x,y,False,jnp.asarray(g["h_ref"]),jnp.asarray(g["alpha"])))
    reference_update = jax.jit(old.make_step("adam",original_geometry,x[:,0],y))
    for _ in range(100):
        current,_ = update(current,rates)
        reference,_ = reference_update(reference,jnp.asarray(expected_c),expected_gamma,rates["centers"][0])
    for state_key in ("params","m","v","gradient"):
        a,b = current[state_key],reference[state_key]
        np.testing.assert_allclose(np.r_[a["b"],a["c"]],b["c"],rtol=2e-10,atol=2e-12)
        for key in ("gamma","centers"):
            np.testing.assert_allclose(a[key],b[key],rtol=2e-10,atol=2e-12)
    np.testing.assert_allclose(current["mse"],reference["mse"],rtol=1e-11)


def test_gradients_and_frozen_state_resume():
    r = row("local")
    p,g,x,y,_,_ = data.setup(r,{"train":24,"validation":16})
    p,x,y = jax.tree.map(jnp.asarray,(p,x,y))
    mse,actual = kernel.evaluate(p,x,y,True)
    value,expected = jax.value_and_grad(kernel.loss)(p,x,y)
    expected["u"] = kernel.tangent(p["u"],expected["u"])
    np.testing.assert_allclose(mse,2*value,rtol=1e-13)
    for k in kernel.GROUPS:
        np.testing.assert_allclose(actual[k],expected[k],rtol=1e-11,atol=1e-14)
    d = kernel.tangent(p["u"],jnp.asarray(np.random.default_rng(7).normal(size=p["u"].shape)))
    def shifted(sign):
        u = p["u"]+sign*1e-5*d
        return {**p,"u":u/jnp.linalg.norm(u,axis=1,keepdims=True)}
    fd = (kernel.loss(shifted(1),x,y)-kernel.loss(shifted(-1),x,y))/2e-5
    np.testing.assert_allclose(fd,jnp.sum(actual["u"]*d),rtol=1e-6,atol=1e-9)
    references = {k:v.copy() for k,v in g.items()}
    initial = kernel.initial_state(p,x,y,True)
    batch = jax.tree.map(lambda a:jnp.stack([a,a]),initial)
    rates = jax.tree.map(lambda *a:jnp.stack(a),data.rates({**r,"setting":"frozen"},g),data.rates(r,g))
    chunk = kernel.make_chunk(x,y,True,jnp.asarray(g["h_ref"]),jnp.asarray(g["alpha"]),7)
    first,_ = chunk(batch,rates)
    whole,_ = chunk(first,rates)
    saved = pickle.loads(pickle.dumps(jax.device_get(first)))
    resumed,_ = chunk(jax.tree.map(jnp.asarray,saved),rates)
    for a,b in zip(jax.tree.leaves(whole),jax.tree.leaves(resumed)):
        np.testing.assert_array_equal(a,b)
    for k in g:
        np.testing.assert_array_equal(g[k],references[k])
    np.testing.assert_array_equal(whole["params"]["gamma"][0],p["gamma"])
    np.testing.assert_array_equal(whole["m"]["gamma"][0],0.)
    np.testing.assert_array_equal(whole["v"]["gamma"][0],0.)
    np.testing.assert_allclose(np.linalg.norm(whole["params"]["u"],axis=-1),1.,atol=1e-14)
    single,_ = chunk(jax.tree.map(lambda a:a[:1],batch),jax.tree.map(lambda a:a[:1],rates))
    for a,b in zip(jax.tree.leaves(single),jax.tree.leaves(jax.tree.map(lambda a:a[:1],first))):
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)
