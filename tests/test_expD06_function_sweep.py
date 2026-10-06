import json

import numpy as np
import pytest
from scipy.integrate import quad

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import function_sweep_100k as study


def test_bounded_matrix_rates_and_paired_initialization():
    rows = study.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 64
    assert [sum(r["resume_from"] == age for r in rows) for age in (0,20000,100000)] == [46,4,14]
    assert len({r["group"] for r in rows if r["resume_from"] < 100000}) == 26
    for seed in (0,1):
        g,initial,_,_ = study.setup("sine",seed,1)
        for name in study.TARGETS:
            for key,value in study.setup(name,seed,1)[1].items():
                np.testing.assert_array_equal(value,initial[key])
    for r in rows:
        readout = g.h if r["setting"] == "A" else np.sqrt(g.h)
        np.testing.assert_allclose([r["rate_bias"],r["rate_gamma"],r["rate_center"]],
                                   .001*np.array([readout,1/g.h,np.sqrt(g.h)]),rtol=3e-16)
        assert r["rate_c_min"] == r["rate_c_max"] == r["rate_bias"]
        assert r["placement"] == "post_optimizer" and r["schedule"] == "constant"
        assert r["epsilon"] == 1e-8 and r["steps"] == 100000


@pytest.mark.parametrize("name",study.TARGETS)
def test_continuous_unit_rms_and_numpy_jax_agreement(name):
    integral,error = quad(lambda x:float(study.target(x,name,np))**2/2,-1,1,
        epsabs=1e-12,epsrel=1e-12,points=[.25],limit=300)
    assert error < 2e-12
    np.testing.assert_allclose(integral,1.,rtol=2e-13,atol=2e-13)
    x = np.linspace(-1,1,7473)
    np.testing.assert_allclose(study.target(jnp.asarray(x),name),study.target(x,name,np),atol=5e-14,rtol=1e-13)
    if name in ("sine","quadratic"):
        np.testing.assert_array_equal(study.target(x,name,np),study.core.target(x,name,np))
    elif name in ("runge","mixed","three_sine","five_sine"):
        np.testing.assert_array_equal(study.target(x,name,np),study.prior.target(x,name,np))


def test_disk_resume_preserves_every_state_leaf_and_trace(tmp_path):
    kwargs = dict(name="chirp",seed=0,samples_per_cell=1)
    study.run_group(output=tmp_path/"split",stop=200,**kwargs)
    study.run_group(output=tmp_path/"split",stop=400,**kwargs)
    study.run_group(output=tmp_path/"whole",stop=400,**kwargs)
    group = study.group_name("chirp",0)
    a,b = [study.prior.read_pickle(tmp_path/root/group/"latest.pkl") for root in ("split","whole")]
    for left,right in zip(jax.tree.leaves(a["state"]),jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left,right)
    np.testing.assert_array_equal(np.concatenate(a["histories"]),np.concatenate(b["histories"]))
    assert np.concatenate(a["histories"]).shape == (400,2,15)
    cfg_path = tmp_path/"split"/group/"configuration.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["target_spec"]["raw_continuous_rms"] = 2.
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="different configuration"):
        study.run_group(output=tmp_path/"split",stop=600,**kwargs)


def test_import_uses_identity_not_position_and_retains_moments(tmp_path):
    rows = [r for r in study.manifest() if r["group"] == study.group_name("sine",1)]
    g,p,x,y = study.setup("sine",1,1)
    source = tmp_path/"source"/rows[0]["origin_group"]
    source.mkdir(parents=True)
    # Reverse order deliberately: the importer must match the physical identity.
    cases = [dict(r) for r in reversed(rows)]
    study.old.write_json(source/"configuration.json",dict(cases=cases,
        source_sha256=study.old.source_hash(),samples_per_cell=1))
    np.savez(source/"initial.npz",**{k:np.asarray(v) for k,v in p.items()})
    initial = study.sweep.initial_state(p,x,y,g.centers)
    batch = jax.tree.map(lambda a:jnp.stack([a]*2),initial)
    rates = map(jnp.asarray,zip(*(study.base.physical_rates(g,.001,r["prescription"],"sqrt_h") for r in cases)))
    state,trace = study.sweep.make_chunk("adam",g,x,y,2)(batch,*rates)
    state["step"] = jnp.full(2,20000,dtype=jnp.int32)
    history = np.repeat(np.asarray(trace[-1:]),20000,axis=0)
    study.old.snapshot(source/"latest.pkl",dict(state=state,histories=[history],monitors=[]))
    np.savez(source/"trace.npz",values=history)
    for age in study.old.SNAPSHOTS:
        study.old.snapshot(source/f"step_{age:05d}.pkl",{**state,"step":jnp.full(2,age,dtype=jnp.int32)})
    destination = tmp_path/"import"
    destination.mkdir()
    imported,histories,_ = study.import_cases(rows,destination,{study.prior.ORIGIN:tmp_path/"source"},p,1)
    for a,b in zip(jax.tree.leaves(imported),jax.tree.leaves(state)):
        np.testing.assert_array_equal(a,np.asarray(b)[::-1])
    np.testing.assert_array_equal(histories[0],history[:,::-1,:])
    rates = tuple(map(jnp.asarray,zip(*(study.base.physical_rates(g,.001,r["prescription"],"sqrt_h") for r in rows))))
    mid,t1 = study.sweep.make_chunk("adam",g,x,y,2)(imported,*rates)
    split,t2 = study.sweep.make_chunk("adam",g,x,y,2)(mid,*rates)
    whole,t4 = study.sweep.make_chunk("adam",g,x,y,4)(imported,*rates)
    for a,b in zip(jax.tree.leaves(split),jax.tree.leaves(whole)):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(np.concatenate([t1,t2]),t4)
    cases[0]["rate_gamma"] *= 2
    study.old.write_json(source/"configuration.json",dict(cases=cases,
        source_sha256=study.old.source_hash(),samples_per_cell=1))
    with pytest.raises(ValueError,match="No unique matching"):
        study.import_cases(rows,destination,{study.prior.ORIGIN:tmp_path/"source"},p,1)
