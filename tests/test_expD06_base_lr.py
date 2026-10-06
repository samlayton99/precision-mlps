import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import base_lr_100k as study
from experiments.expD06_fixed_center_scales import lr_sweep as sweep, lr_sweep_run as old


def test_matrix_rates_and_shared_initialization():
    rows = study.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 120
    assert [sum(r["resume_from"] == age for r in rows) for age in (0,20000,100000)] == [102,12,6]
    g = study.prior.core.geometry(467)
    for r in rows:
        a = g.h if r["prescription"] == "h_inv_h" else np.sqrt(g.h)
        c = np.sqrt(g.h) if r["center_factor"] == "sqrt_h" else 1.
        np.testing.assert_allclose([r["rate_bias"],r["rate_gamma"],r["rate_center"]],
                                   r["base_lr"]*np.array([a,1/g.h,c]),rtol=3e-16)
        assert r["rate_c_min"] == r["rate_c_max"] == r["rate_bias"]
        assert r["placement"] == "post_optimizer" and r["schedule"] == "constant"
        assert r["steps"] == 100000 and r["epsilon"] == 1e-8
    for seed in (0,1):
        starts = [study.prior.setup(name,seed,1)[1] for name in study.TARGETS]
        for p in starts[1:]:
            for key in p:
                np.testing.assert_array_equal(p[key],starts[0][key])
    x = -1+2*(np.arange(32768)+.5)/32768
    for name in study.TARGETS:
        np.testing.assert_allclose(np.mean(study.prior.target(x,name,np)**2),1.,atol=1e-10)


def test_base_rate_changes_updates_without_rescaling_moment_inputs():
    g,p,x,y = study.prior.setup("mixed",0,1)
    initial = sweep.initial_state(p,x,y,g.centers)
    step = jax.jit(sweep.make_step("adam",g,x,y))
    for _,arm,center in study.SETTINGS:
        anchor_rates = study.physical_rates(g,.001,arm,center)
        expected_c,expected_g = sweep.rates(g,"adam",arm)
        np.testing.assert_array_equal(anchor_rates[0],expected_c)
        assert anchor_rates[1] == expected_g
        assert anchor_rates[2] == sweep.center_rate(g,"adam",center)
        anchor,_ = step(initial,*anchor_rates)
        for base in study.BASE_RATES:
            rates = study.physical_rates(g,base,arm,center)
            result,_ = step(initial,*rates)
            for moment in ("m","v"):
                for a,b in zip(jax.tree.leaves(result[moment]),jax.tree.leaves(anchor[moment])):
                    np.testing.assert_array_equal(a,b)
            for key in p:
                np.testing.assert_allclose(result["params"][key]-p[key],
                    (anchor["params"][key]-p[key])*(base/.001),atol=3e-15,rtol=1e-10)


def test_persisted_resume_and_configuration_guard(tmp_path):
    kwargs = dict(name="five_sine",seed=0,base_lr=.003,samples_per_cell=1)
    study.run_group(output=tmp_path/"split",stop=200,**kwargs)
    study.run_group(output=tmp_path/"split",stop=400,**kwargs)
    study.run_group(output=tmp_path/"whole",stop=400,**kwargs)
    group = study.group_name("five_sine",0,.003)
    a,b = [study.prior.read_pickle(tmp_path/root/group/"latest.pkl") for root in ("split","whole")]
    for left,right in zip(jax.tree.leaves(a["state"]),jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left,right)
    np.testing.assert_array_equal(np.concatenate(a["histories"]),np.concatenate(b["histories"]))
    assert np.concatenate(a["histories"]).shape == (400,4,15)
    cfg_path = tmp_path/"split"/group/"configuration.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["cases"][0]["base_lr"] = .01
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="different configuration"):
        study.run_group(output=tmp_path/"split",stop=600,**kwargs)


def test_import_all_state_fields_from_both_center_groups(tmp_path):
    g,p,x,y = study.prior.setup("mixed",1,1)
    rows = [r for r in study.manifest() if r["group"] == study.group_name("mixed",1,.001)]
    expected = {}
    for center in ("sqrt_h","one"):
        folder = tmp_path/"origin"/old.group_name(512,"mixed","adam",1,center)
        folder.mkdir(parents=True)
        cases = [r for r in sweep.manifest((1,),(center,))
                 if (r["width"],r["target"],r["optimizer"]) == (512,"mixed","adam")]
        old.write_json(folder/"configuration.json",dict(cases=cases,source_sha256=old.source_hash(),samples_per_cell=1))
        np.savez(folder/"initial.npz",**{k:np.asarray(v) for k,v in p.items()})
        initial = sweep.initial_state(p,x,y,g.centers)
        batch = jax.tree.map(lambda a:jnp.stack([a]*9),initial)
        rc,rg = map(jnp.asarray,zip(*(sweep.rates(g,"adam",r[0]) for r in sweep.PRESCRIPTIONS)))
        rt = jnp.full(9,sweep.center_rate(g,"adam",center))
        state,trace = sweep.make_chunk("adam",g,x,y,2)(batch,rc,rg,rt)
        state["step"] = jnp.full(9,20000,dtype=jnp.int32)
        history = np.repeat(np.asarray(trace[-1:]),20000,axis=0)
        old.snapshot(folder/"latest.pkl",dict(state=state,histories=[history],monitors=[]))
        np.savez(folder/"trace.npz",values=history)
        for age in old.SNAPSHOTS:
            old.snapshot(folder/f"step_{age:05d}.pkl",{**state,"step":jnp.full(9,age,dtype=jnp.int32)})
        for i,case in enumerate(cases):
            expected[case["prescription"],center] = study.selected(state,i)
    destination = tmp_path/"imported"
    destination.mkdir()
    state,histories,_ = study.import_cases(rows,destination,tmp_path/"origin",None,p,1)
    assert np.concatenate(histories).shape == (20000,3,15)
    for i,row in enumerate(rows):
        for a,b in zip(jax.tree.leaves(study.selected(state,i)),
                       jax.tree.leaves(expected[row["prescription"],row["center_factor"]])):
            np.testing.assert_array_equal(a,b)
    rc,rg,rt = map(jnp.asarray,zip(*(study.physical_rates(g,.001,r["prescription"],r["center_factor"]) for r in rows)))
    two,first = sweep.make_chunk("adam",g,x,y,2)(state,rc,rg,rt)
    old.snapshot(destination/"resume.pkl",two)
    restored = study.prior.read_pickle(destination/"resume.pkl")
    resumed,last = sweep.make_chunk("adam",g,x,y,2)(restored,rc,rg,rt)
    whole,trace = sweep.make_chunk("adam",g,x,y,4)(state,rc,rg,rt)
    for a,b in zip(jax.tree.leaves(resumed),jax.tree.leaves(whole)):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(np.concatenate([first,last]),trace)


def test_failed_member_does_not_change_other_trajectories():
    g,p,x,y = study.prior.setup("mixed",0,1)
    state = sweep.initial_state(p,x,y,g.centers)
    batch = jax.tree.map(lambda a:jnp.stack([a,a]),state)
    batch["m"]["gamma"] = batch["m"]["gamma"].at[0,0].set(jnp.nan)
    rc,rg,rt = study.physical_rates(g,.001,"h_inv_h","one")
    actual,trace = sweep.make_chunk("adam",g,x,y,2)(batch,jnp.stack([rc,rc]),jnp.array([rg,rg]),jnp.array([rt,rt]))
    expected = sweep.make_step("adam",g,x,y)(state,rc,rg,rt)[0]
    expected = sweep.make_step("adam",g,x,y)(expected,rc,rg,rt)[0]
    assert actual["failed_at"].tolist() == [1,0]
    assert np.all(np.isnan(trace[:,0,:])) and np.all(np.isfinite(trace[:,1,:]))
    for a,b in zip(jax.tree.leaves(study.selected(actual,1)),jax.tree.leaves(expected)):
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


def test_volume_publication_keeps_periodic_endpoint_and_failure_checkpoints(tmp_path):
    pytest.importorskip("modal")
    from experiments.expD06_fixed_center_scales.base_lr_100k_modal import publisher
    commits = []
    publish = publisher(tmp_path,10400,lambda:commits.append(age))
    for age in (1000,2000,5000,5000,6000,10000,10400,10400):
        (tmp_path/"status.json").write_text(json.dumps(dict(step=age,failed_at=[0,0])))
        publish()
    assert commits == [5000,10000,10400]
    age = 10600
    (tmp_path/"status.json").write_text(json.dumps(dict(step=age,failed_at=[10501,10520])))
    publish()
    assert commits[-1] == 10600


def test_selection_uses_both_seeds_window_score_and_lower_rate_tie_break():
    from experiments.expD06_fixed_center_scales.base_lr_100k_analysis import rankings
    endpoints = [{**r,"failed_at":0,"recorded_updates":100000,
                  "window_20k":2.,"window_50k":1.,"window_100k":.1}
                 for r in study.manifest()]
    for r in endpoints:
        if r["target"]=="mixed" and r["setting"]=="A":
            r["window_100k"] = .02 if r["base_lr"]==.003 else .1
            if r["base_lr"]==.0001:
                r["window_100k"] = 1e-12 if r["seed"]==0 else 1.
            if r["base_lr"]==.001:
                r["window_100k"] = 1e-15
                r["failed_at"] = 99000 if r["seed"] else 0
        if r["target"]=="runge" and r["setting"]=="D":
            r["failed_at"] = 99000
    pairs,selected = rankings(endpoints)
    assert len(pairs)==60 and len(selected)==12
    assert next(r for r in selected if (r["target"],r["setting"])==("mixed","A"))["base_lr"]==.003
    assert next(r for r in selected if (r["target"],r["setting"])==("five_sine","A"))["base_lr"]==.0001
    assert not next(r for r in selected if (r["target"],r["setting"])==("runge","D"))["eligible"]


def test_window_score_and_travel_do_not_confuse_endpoint_with_average():
    from experiments.expD06_fixed_center_scales.base_lr_100k_analysis import scores
    row = study.manifest()[0]
    trace = np.full((100000,15),1e-9)
    trace[-1,0] = 2e-3
    result,_ = scores(row,trace,0)
    np.testing.assert_allclose(result["window_100k"],(1999e-9+2e-3)/2000)
    assert result["window_100k"] != trace[-1,0]
    assert result["first_2k_window_below"]["1e-08"]==2000
    np.testing.assert_allclose(result["travel_intervals"][0]["slope_path"],100e-9)


def test_cached_features_preserve_chunked_refit_evaluation():
    from experiments.expD06_fixed_center_scales import diagnostics
    from experiments.expD06_fixed_center_scales.base_lr_100k_analysis import block_prediction
    x = diagnostics.midpoint_grid(8193)
    centers = np.linspace(-1.1,1.1,65)
    gamma = np.linspace(.1,40,65)
    coefficients = np.random.default_rng(0).normal(size=66)*1e4
    expected = diagnostics.prediction(x,centers,coefficients,gamma)
    actual = block_prediction(diagnostics.features(x,centers,gamma),coefficients)
    np.testing.assert_array_equal(actual,expected)
